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

import io.github.jbellis.jvector.annotations.Experimental;
import dev.ludovic.netlib.blas.BLAS;
import dev.ludovic.netlib.lapack.LAPACK;
import org.netlib.util.intW;

/**
 * The BLAS and LAPACK routines that ASH training uses, with netlib's argument conventions:
 * column-major arrays, Fortran option letters as strings, and LAPACK status in {@code info}.
 *
 * <p>JVector calls the system BLAS and LAPACK through netlib's JNI connector wherever it loads. The
 * connector's prebuilt binary needs glibc 2.34, so it does not load on distributions such as Ubuntu
 * 20.04 and 22.04; there, on Java 22 and later with jvector-native on the class path, JVector calls the
 * same libraries ({@code libblas.so.3} and {@code liblapack.so.3}, or the libraries named by netlib's
 * {@code dev.ludovic.netlib.blas.nativeLib}/{@code nativeLibPath} and
 * {@code dev.ludovic.netlib.lapack.nativeLib}/{@code nativeLibPath} properties) through the Foreign
 * Function and Memory API, and uses netlib's pure-Java implementation when they cannot be loaded. As
 * with the native vectorization provider, {@code --enable-native-access} only silences the JVM's
 * warning. Otherwise, as on older Java versions, {@link BLAS#getInstance()} and
 * {@link LAPACK#getInstance()} decide.</p>
 *
 * <p>This interface exists for JVector's own use; it is not a general linear-algebra API.</p>
 */
@Experimental
public interface LinearAlgebra {
    /** The implementation JVector uses, chosen once per JVM. */
    static LinearAlgebra getInstance() {
        return NetlibLinearAlgebra.Holder.INSTANCE;
    }

    /** Adapts netlib's interfaces. */
    static LinearAlgebra netlib(BLAS blas, LAPACK lapack) {
        return new NetlibLinearAlgebra(blas, lapack);
    }

    /** Which libraries this implementation calls, for diagnostics. */
    String description();

    /** {@code C = alpha * op(A) * op(B) + beta * C}, double precision. */
    void dgemm(String transa, String transb, int m, int n, int k, double alpha, double[] a, int lda,
               double[] b, int ldb, double beta, double[] c, int ldc);

    /** {@code C = alpha * op(A) * op(B) + beta * C}, single precision. */
    void sgemm(String transa, String transb, int m, int n, int k, float alpha, float[] a, int lda,
               float[] b, int ldb, float beta, float[] c, int ldc);

    /** {@code C = alpha * op(A) * op(A)^T + beta * C} for symmetric {@code C}, double precision. */
    void dsyrk(String uplo, String trans, int n, int k, double alpha, double[] a, int lda,
               double beta, double[] c, int ldc);

    /** {@code y = alpha * A * x + beta * y} for symmetric {@code A}, double precision. */
    void dsymv(String uplo, int n, double alpha, double[] a, int lda, double[] x, int incx,
               double beta, double[] y, int incy);

    /** Divide-and-conquer singular value decomposition, double precision. */
    void dgesdd(String jobz, int m, int n, double[] a, int lda, double[] s, double[] u, int ldu,
                double[] vt, int ldvt, double[] work, int lwork, int[] iwork, intW info);

    /** Divide-and-conquer singular value decomposition, single precision. */
    void sgesdd(String jobz, int m, int n, float[] a, int lda, float[] s, float[] u, int ldu,
                float[] vt, int ldvt, float[] work, int lwork, int[] iwork, intW info);

    /** Divide-and-conquer eigendecomposition of a symmetric matrix, double precision. */
    void dsyevd(String jobz, String uplo, int n, double[] a, int lda, double[] w, double[] work,
                int lwork, int[] iwork, int liwork, intW info);
}
