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

import dev.ludovic.netlib.blas.BLAS;
import dev.ludovic.netlib.blas.NativeBLAS;
import dev.ludovic.netlib.lapack.LAPACK;
import dev.ludovic.netlib.lapack.NativeLAPACK;
import org.netlib.util.intW;

import java.util.logging.Logger;

/** {@link LinearAlgebra} through netlib's interfaces, and the per-JVM choice of implementation. */
final class NetlibLinearAlgebra implements LinearAlgebra {
    private static final Logger LOG = Logger.getLogger(LinearAlgebra.class.getName());
    // Present only on Java 22 and later (jvector-native); calls the system libraries through FFM.
    private static final String NATIVE = "io.github.jbellis.jvector.vector.NativeLinearAlgebra";

    private final BLAS blas;
    private final LAPACK lapack;

    NetlibLinearAlgebra(BLAS blas, LAPACK lapack) {
        this.blas = blas;
        this.lapack = lapack;
    }

    static final class Holder {
        static final LinearAlgebra INSTANCE = choose();
    }

    /**
     * netlib's JNI connector when both its BLAS and LAPACK load: it passes Java arrays to the system
     * libraries in place. Otherwise jvector-native's implementation when it provides one, which reaches
     * the same libraries where the connector's prebuilt binary cannot load (it needs glibc 2.34),
     * through libjvector's JNI entry points (arrays in place) or else FFM (arrays copied); it returns
     * null when native access is denied, and netlib's pure-Java implementation when the system
     * libraries are missing. Otherwise netlib chooses, as before.
     */
    private static LinearAlgebra choose() {
        LinearAlgebra chosen = connector();
        if (chosen == null) {
            try {
                chosen = (LinearAlgebra) Class.forName(NATIVE).getMethod("create").invoke(null);
            } catch (ClassNotFoundException e) {
                // Before Java 22, or without jvector-native on the class path.
            } catch (ReflectiveOperationException | LinkageError e) {
                LOG.warning("Native BLAS and LAPACK through FFM are unavailable: " + e);
            }
        }
        if (chosen == null) {
            chosen = new NetlibLinearAlgebra(BLAS.getInstance(), LAPACK.getInstance());
        }
        LOG.info("ASH training uses BLAS and LAPACK through " + chosen.description());
        return chosen;
    }

    /** netlib's JNI connector for both BLAS and LAPACK, or null when either one does not load. */
    static LinearAlgebra connector() {
        try {
            return new NetlibLinearAlgebra(NativeBLAS.getInstance(), NativeLAPACK.getInstance());
        } catch (RuntimeException | LinkageError e) {
            return null;
        }
    }

    @Override
    public String description() {
        return "netlib (" + blas.getClass().getSimpleName() + ", " + lapack.getClass().getSimpleName() + ")";
    }

    @Override
    public void dgemm(String transa, String transb, int m, int n, int k, double alpha, double[] a, int lda,
                      double[] b, int ldb, double beta, double[] c, int ldc) {
        blas.dgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

    @Override
    public void sgemm(String transa, String transb, int m, int n, int k, float alpha, float[] a, int lda,
                      float[] b, int ldb, float beta, float[] c, int ldc) {
        blas.sgemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

    @Override
    public void dsyrk(String uplo, String trans, int n, int k, double alpha, double[] a, int lda,
                      double beta, double[] c, int ldc) {
        blas.dsyrk(uplo, trans, n, k, alpha, a, lda, beta, c, ldc);
    }

    @Override
    public void dsymv(String uplo, int n, double alpha, double[] a, int lda, double[] x, int incx,
                      double beta, double[] y, int incy) {
        blas.dsymv(uplo, n, alpha, a, lda, x, incx, beta, y, incy);
    }

    @Override
    public void dgesdd(String jobz, int m, int n, double[] a, int lda, double[] s, double[] u, int ldu,
                       double[] vt, int ldvt, double[] work, int lwork, int[] iwork, intW info) {
        lapack.dgesdd(jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, iwork, info);
    }

    @Override
    public void sgesdd(String jobz, int m, int n, float[] a, int lda, float[] s, float[] u, int ldu,
                       float[] vt, int ldvt, float[] work, int lwork, int[] iwork, intW info) {
        lapack.sgesdd(jobz, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, iwork, info);
    }

    @Override
    public void dsyevd(String jobz, String uplo, int n, double[] a, int lda, double[] w, double[] work,
                       int lwork, int[] iwork, int liwork, intW info) {
        lapack.dsyevd(jobz, uplo, n, a, lda, w, work, lwork, iwork, liwork, info);
    }
}
