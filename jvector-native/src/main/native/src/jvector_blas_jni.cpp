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

// JNI entry points for io.github.jbellis.jvector.vector.NativeBlasJni: the seven BLAS and LAPACK routines ASH
// training uses, called with Java arrays in place, as netlib's JNI connector calls them. Each array is pinned with
// GetPrimitiveArrayCritical for the call, which hands native code the heap address without copying while the thread
// stays "in native", so safepoints proceed (only garbage collection may wait, as with the connector).
//
// Unlike the connector, the library does not open the BLAS and LAPACK libraries itself: Java finds each routine
// through FFM and passes its address. Calling dlopen would make this library require glibc 2.34 (where libdl moved
// into libc), which is why the connector does not load on older distributions.
//
// Fortran conventions: every argument by reference, 32-bit integers (LP64), and after the arguments one hidden
// size_t length per option letter, as gfortran passes them.

#include <jni.h>

#include <cstddef>
#include <cstdint>

namespace {

using dgemm_fn = void (*)(const char*, const char*, const int*, const int*, const int*, const double*, const double*,
                          const int*, const double*, const int*, const double*, double*, const int*, size_t, size_t);
using sgemm_fn = void (*)(const char*, const char*, const int*, const int*, const int*, const float*, const float*,
                          const int*, const float*, const int*, const float*, float*, const int*, size_t, size_t);
using dsyrk_fn = void (*)(const char*, const char*, const int*, const int*, const double*, const double*, const int*,
                          const double*, double*, const int*, size_t, size_t);
using dsymv_fn = void (*)(const char*, const int*, const double*, const double*, const int*, const double*,
                          const int*, const double*, double*, const int*, size_t);
using dgesdd_fn = void (*)(const char*, const int*, const int*, double*, const int*, double*, double*, const int*,
                           double*, const int*, double*, const int*, int*, int*, size_t);
using sgesdd_fn = void (*)(const char*, const int*, const int*, float*, const int*, float*, float*, const int*,
                           float*, const int*, float*, const int*, int*, int*, size_t);
using dsyevd_fn = void (*)(const char*, const char*, const int*, double*, const int*, double*, double*, const int*,
                           int*, const int*, int*, size_t, size_t);

constexpr size_t LETTER = 1; // hidden length of a one-letter option

// Pins arrays for one call and unpins them, in reverse order, when it goes out of scope. Arrays the routine only
// reads are released with JNI_ABORT, so a JVM that did copy one need not copy it back. No other JNI function may be
// called while arrays are pinned, and none is: once a pin fails (the JVM has thrown OutOfMemoryError), no more are
// taken and the routine is not called.
class Pins {
public:
    explicit Pins(JNIEnv* env) : env_(env) {}
    Pins(const Pins&) = delete;
    Pins& operator=(const Pins&) = delete;

    ~Pins() {
        for (int i = count_ - 1; i >= 0; i--) {
            env_->ReleasePrimitiveArrayCritical(arrays_[i], addresses_[i], modes_[i]);
        }
    }

    template <typename T>
    T* read(jarray array) { return static_cast<T*>(pin(array, JNI_ABORT)); }

    template <typename T>
    T* write(jarray array) { return static_cast<T*>(pin(array, 0)); }

    bool ok() const { return ok_; }

private:
    void* pin(jarray array, jint mode) {
        if (!ok_) return nullptr;
        void* address = env_->GetPrimitiveArrayCritical(array, nullptr);
        if (address == nullptr) {
            ok_ = false;
            return nullptr;
        }
        arrays_[count_] = array;
        addresses_[count_] = address;
        modes_[count_] = mode;
        count_++;
        return address;
    }

    static constexpr int MAX = 6;
    JNIEnv* env_;
    jarray arrays_[MAX];
    void* addresses_[MAX];
    jint modes_[MAX];
    int count_ = 0;
    bool ok_ = true;
};

template <typename F>
F routine(jlong address) { return reinterpret_cast<F>(static_cast<intptr_t>(address)); }

} // namespace

extern "C" {

// Changes when the entry points below change, so Java can tell an older library from a matching one.
JNIEXPORT jint JNICALL Java_io_github_jbellis_jvector_vector_NativeBlasJni_version(JNIEnv*, jclass) {
    return 1;
}

JNIEXPORT void JNICALL Java_io_github_jbellis_jvector_vector_NativeBlasJni_dgemm(
        JNIEnv* env, jclass, jlong fn, jbyte transa, jbyte transb, jint m, jint n, jint k, jdouble alpha,
        jdoubleArray a, jint lda, jdoubleArray b, jint ldb, jdouble beta, jdoubleArray c, jint ldc) {
    char ta = static_cast<char>(transa), tb = static_cast<char>(transb);
    Pins pins(env);
    auto* ap = pins.read<double>(a);
    auto* bp = pins.read<double>(b);
    auto* cp = pins.write<double>(c);
    if (!pins.ok()) return;
    routine<dgemm_fn>(fn)(&ta, &tb, &m, &n, &k, &alpha, ap, &lda, bp, &ldb, &beta, cp, &ldc, LETTER, LETTER);
}

JNIEXPORT void JNICALL Java_io_github_jbellis_jvector_vector_NativeBlasJni_sgemm(
        JNIEnv* env, jclass, jlong fn, jbyte transa, jbyte transb, jint m, jint n, jint k, jfloat alpha,
        jfloatArray a, jint lda, jfloatArray b, jint ldb, jfloat beta, jfloatArray c, jint ldc) {
    char ta = static_cast<char>(transa), tb = static_cast<char>(transb);
    Pins pins(env);
    auto* ap = pins.read<float>(a);
    auto* bp = pins.read<float>(b);
    auto* cp = pins.write<float>(c);
    if (!pins.ok()) return;
    routine<sgemm_fn>(fn)(&ta, &tb, &m, &n, &k, &alpha, ap, &lda, bp, &ldb, &beta, cp, &ldc, LETTER, LETTER);
}

JNIEXPORT void JNICALL Java_io_github_jbellis_jvector_vector_NativeBlasJni_dsyrk(
        JNIEnv* env, jclass, jlong fn, jbyte uplo, jbyte trans, jint n, jint k, jdouble alpha,
        jdoubleArray a, jint lda, jdouble beta, jdoubleArray c, jint ldc) {
    char ul = static_cast<char>(uplo), tr = static_cast<char>(trans);
    Pins pins(env);
    auto* ap = pins.read<double>(a);
    auto* cp = pins.write<double>(c);
    if (!pins.ok()) return;
    routine<dsyrk_fn>(fn)(&ul, &tr, &n, &k, &alpha, ap, &lda, &beta, cp, &ldc, LETTER, LETTER);
}

JNIEXPORT void JNICALL Java_io_github_jbellis_jvector_vector_NativeBlasJni_dsymv(
        JNIEnv* env, jclass, jlong fn, jbyte uplo, jint n, jdouble alpha, jdoubleArray a, jint lda,
        jdoubleArray x, jint incx, jdouble beta, jdoubleArray y, jint incy) {
    char ul = static_cast<char>(uplo);
    Pins pins(env);
    auto* ap = pins.read<double>(a);
    auto* xp = pins.read<double>(x);
    auto* yp = pins.write<double>(y);
    if (!pins.ok()) return;
    routine<dsymv_fn>(fn)(&ul, &n, &alpha, ap, &lda, xp, &incx, &beta, yp, &incy, LETTER);
}

JNIEXPORT jint JNICALL Java_io_github_jbellis_jvector_vector_NativeBlasJni_dgesdd(
        JNIEnv* env, jclass, jlong fn, jbyte jobz, jint m, jint n, jdoubleArray a, jint lda, jdoubleArray s,
        jdoubleArray u, jint ldu, jdoubleArray vt, jint ldvt, jdoubleArray work, jint lwork, jintArray iwork) {
    char job = static_cast<char>(jobz);
    int info = 0;
    Pins pins(env);
    auto* ap = pins.write<double>(a);
    auto* sp = pins.write<double>(s);
    auto* up = pins.write<double>(u);
    auto* vtp = pins.write<double>(vt);
    auto* workp = pins.write<double>(work);
    auto* iworkp = pins.write<int>(iwork);
    if (!pins.ok()) return 0;
    routine<dgesdd_fn>(fn)(&job, &m, &n, ap, &lda, sp, up, &ldu, vtp, &ldvt, workp, &lwork, iworkp, &info, LETTER);
    return info;
}

JNIEXPORT jint JNICALL Java_io_github_jbellis_jvector_vector_NativeBlasJni_sgesdd(
        JNIEnv* env, jclass, jlong fn, jbyte jobz, jint m, jint n, jfloatArray a, jint lda, jfloatArray s,
        jfloatArray u, jint ldu, jfloatArray vt, jint ldvt, jfloatArray work, jint lwork, jintArray iwork) {
    char job = static_cast<char>(jobz);
    int info = 0;
    Pins pins(env);
    auto* ap = pins.write<float>(a);
    auto* sp = pins.write<float>(s);
    auto* up = pins.write<float>(u);
    auto* vtp = pins.write<float>(vt);
    auto* workp = pins.write<float>(work);
    auto* iworkp = pins.write<int>(iwork);
    if (!pins.ok()) return 0;
    routine<sgesdd_fn>(fn)(&job, &m, &n, ap, &lda, sp, up, &ldu, vtp, &ldvt, workp, &lwork, iworkp, &info, LETTER);
    return info;
}

JNIEXPORT jint JNICALL Java_io_github_jbellis_jvector_vector_NativeBlasJni_dsyevd(
        JNIEnv* env, jclass, jlong fn, jbyte jobz, jbyte uplo, jint n, jdoubleArray a, jint lda, jdoubleArray w,
        jdoubleArray work, jint lwork, jintArray iwork, jint liwork) {
    char job = static_cast<char>(jobz), ul = static_cast<char>(uplo);
    int info = 0;
    Pins pins(env);
    auto* ap = pins.write<double>(a);
    auto* wp = pins.write<double>(w);
    auto* workp = pins.write<double>(work);
    auto* iworkp = pins.write<int>(iwork);
    if (!pins.ok()) return 0;
    routine<dsyevd_fn>(fn)(&job, &ul, &n, ap, &lda, wp, workp, &lwork, iworkp, &liwork, &info, LETTER, LETTER);
    return info;
}

} // extern "C"
