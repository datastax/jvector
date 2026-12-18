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
package io.github.jbellis.jvector.vector;

import io.github.jbellis.jvector.vector.cnative.LibraryLoader;

/**
 * libjvector's JNI entry points for the BLAS and LAPACK routines ASH training uses (src/jvector_blas_jni.cpp). Each
 * takes the routine's address, found through FFM, and calls it with the Java arrays pinned in place, as netlib's JNI
 * connector does: no copies, and the thread stays in native code, so safepoints do not wait for the call. Option
 * letters are passed as bytes; LAPACK routines return their {@code info}.
 */
final class NativeBlasJni {
    /** The entry points' version, which libjvector's {@code version()} must match. */
    static final int VERSION = 1;

    private NativeBlasJni() {}

    /** Whether libjvector loads and provides entry points of this {@link #VERSION}. */
    static boolean available() {
        try {
            return LibraryLoader.loadJvector() && version() == VERSION;
        } catch (UnsatisfiedLinkError | IllegalCallerException e) {
            return false; // an older libjvector without the entry points, or native access denied
        }
    }

    static native int version();

    static native void dgemm(long fn, byte transa, byte transb, int m, int n, int k, double alpha, double[] a, int lda,
                             double[] b, int ldb, double beta, double[] c, int ldc);

    static native void sgemm(long fn, byte transa, byte transb, int m, int n, int k, float alpha, float[] a, int lda,
                             float[] b, int ldb, float beta, float[] c, int ldc);

    static native void dsyrk(long fn, byte uplo, byte trans, int n, int k, double alpha, double[] a, int lda,
                             double beta, double[] c, int ldc);

    static native void dsymv(long fn, byte uplo, int n, double alpha, double[] a, int lda, double[] x, int incx,
                             double beta, double[] y, int incy);

    static native int dgesdd(long fn, byte jobz, int m, int n, double[] a, int lda, double[] s, double[] u, int ldu,
                             double[] vt, int ldvt, double[] work, int lwork, int[] iwork);

    static native int sgesdd(long fn, byte jobz, int m, int n, float[] a, int lda, float[] s, float[] u, int ldu,
                             float[] vt, int ldvt, float[] work, int lwork, int[] iwork);

    static native int dsyevd(long fn, byte jobz, byte uplo, int n, double[] a, int lda, double[] w, double[] work,
                             int lwork, int[] iwork, int liwork);
}
