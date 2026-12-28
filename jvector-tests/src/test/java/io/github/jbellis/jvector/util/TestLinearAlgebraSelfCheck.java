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
package io.github.jbellis.jvector.util;

import dev.ludovic.netlib.blas.JavaBLAS;
import dev.ludovic.netlib.lapack.JavaLAPACK;
import org.junit.Test;
import org.netlib.util.intW;

import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

/** The self-check accepts a correct library and rejects one whose products are wrong, finite or not. */
public class TestLinearAlgebraSelfCheck {
    private static final LinearAlgebra JAVA = LinearAlgebra.netlib(JavaBLAS.getInstance(), JavaLAPACK.getInstance());

    @Test
    public void correctProductsPass() {
        assertNull(LinearAlgebraSelfCheck.failure(JAVA));
        // Whatever JVector uses here passed the same check when it was chosen.
        assertNull(LinearAlgebraSelfCheck.failure(LinearAlgebra.getInstance()));
    }

    @Test
    public void nonFiniteSgemmFails() {
        String failure = LinearAlgebraSelfCheck.failure(new Broken(false, Float.NaN, 0));
        assertNotNull(failure);
        assertTrue(failure, failure.startsWith("sgemm"));
    }

    @Test
    public void slightlyWrongDgemmFails() {
        // Finite and close: training would accept it, so the check must not.
        String failure = LinearAlgebraSelfCheck.failure(new Broken(true, 0, 1e-6));
        assertNotNull(failure);
        assertTrue(failure, failure.startsWith("dgemm"));
    }

    @Test
    public void wrongOnlyOnALaterCallFails() {
        var broken = new Broken(false, 0, 0);
        broken.wrongFromCall = 3; // the third repeat of the first layout's sgemm
        broken.floatError = 1f;
        assertNotNull(LinearAlgebraSelfCheck.failure(broken));
    }

    @Test
    public void aFailingCallFails() {
        var broken = new Broken(true, 0, 0) {
            @Override
            public void dgemm(String transa, String transb, int m, int n, int k, double alpha, Doubles a, int lda,
                              Doubles b, int ldb, double beta, Doubles c, int ldc) {
                throw new IllegalStateException("library crashed");
            }
        };
        String failure = LinearAlgebraSelfCheck.failure(broken);
        assertNotNull(failure);
        assertTrue(failure, failure.contains("library crashed"));
    }

    /** netlib's Java implementation with one element of each product of the chosen precision changed. */
    private static class Broken implements LinearAlgebra {
        final boolean breakDouble;
        float floatError;
        final double doubleError;
        int wrongFromCall = 1;
        private int floatCalls;

        Broken(boolean breakDouble, float floatError, double doubleError) {
            this.breakDouble = breakDouble;
            this.floatError = floatError;
            this.doubleError = doubleError;
        }

        @Override
        public String description() {
            return "broken";
        }

        @Override
        public Buffers buffers() {
            return JAVA.buffers();
        }

        @Override
        public void dgemm(String transa, String transb, int m, int n, int k, double alpha, Doubles a, int lda,
                          Doubles b, int ldb, double beta, Doubles c, int ldc) {
            JAVA.dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            if (breakDouble) c.set(17, c.get(17) + doubleError);
        }

        @Override
        public void sgemm(String transa, String transb, int m, int n, int k, float alpha, Floats a, int lda,
                          Floats b, int ldb, float beta, Floats c, int ldc) {
            JAVA.sgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
            if (!breakDouble && ++floatCalls >= wrongFromCall) c.set(5, c.get(5) + floatError);
        }

        @Override
        public void dsyrk(String uplo, String trans, int n, int k, double alpha, Doubles a, int lda, double beta,
                          Doubles c, int ldc) {
            JAVA.dsyrk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
        }

        @Override
        public void dsymv(String uplo, int n, double alpha, Doubles a, int lda, Doubles x, int incx, double beta,
                          Doubles y, int incy) {
            JAVA.dsymv(uplo, n, alpha, a, lda, x, incx, beta, y, incy);
        }

        @Override
        public void dgesdd(String jobz, int m, int n, Doubles a, int lda, Doubles s, Doubles u, int ldu, Doubles vt,
                           int ldvt, Doubles work, int lwork, Ints iwork, intW info) {
            JAVA.dgesdd(jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, iwork, info);
        }

        @Override
        public void sgesdd(String jobz, int m, int n, Floats a, int lda, Floats s, Floats u, int ldu, Floats vt,
                           int ldvt, Floats work, int lwork, Ints iwork, intW info) {
            JAVA.sgesdd(jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, iwork, info);
        }

        @Override
        public void dsyevd(String jobz, String uplo, int n, Doubles a, int lda, Doubles w, Doubles work, int lwork,
                           Ints iwork, int liwork, intW info) {
            JAVA.dsyevd(jobz, uplo, n, a, lda, w, work, lwork, iwork, liwork, info);
        }
    }
}
