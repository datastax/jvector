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

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.Optional;
import java.util.logging.Logger;

/**
 * Sets the BLAS thread count in the native library that netlib loads for JVector's BLAS and LAPACK
 * calls: {@code dev.ludovic.netlib.blas.nativeLibPath}, else {@code dev.ludovic.netlib.blas.nativeLib},
 * else {@code libblas.so.3}. Opening it again returns the handle netlib uses.
 */
final class NativeBlasThreads {
    private static final Logger LOG = Logger.getLogger(NativeBlasThreads.class.getName());
    private static final Control CONTROL = find();

    private NativeBlasThreads() {
    }

    /** Applies the count and returns the value to restore, or -1 when no supported library is loaded. */
    static int set(int threads) {
        return CONTROL == null ? -1 : CONTROL.set(threads);
    }

    /** The mechanism in use, for diagnostics. */
    static String description() {
        return CONTROL == null ? "none" : CONTROL.name;
    }

    /**
     * Thread-local setters apply and restore per thread. A process-wide setter is shared by every
     * thread, so its scopes are reference counted: the first open scope saves the process count and
     * applies its own, later scopes join without changing it, and the saved count returns when the
     * last scope closes. A scope's restore value is then {@link #RELEASE}, which closes that scope.
     */
    static final class Control {
        /** Returned to process-wide scopes; passing it back releases the scope. Never a real count. */
        static final int RELEASE = Integer.MAX_VALUE;

        final String name;
        final MethodHandle setter;   // int f(int) returning the previous value, or void f(int)
        final MethodHandle getter;   // int f(void), for void setters
        final boolean global;
        private int openScopes;      // process-wide only, guarded by this
        private int savedCount;      // process count before the first open scope
        private int appliedCount;    // count applied by the first open scope

        Control(String name, MethodHandle setter, MethodHandle getter, boolean global) {
            this.name = name;
            this.setter = setter;
            this.getter = getter;
            this.global = global;
        }

        int set(int threads) {
            try {
                if (!global) {
                    if (getter == null) return (int) setter.invokeExact(threads);
                    int previous = (int) getter.invokeExact();
                    if (previous != threads) setter.invokeExact(threads);
                    return previous;
                }
                synchronized (this) {
                    if (threads == RELEASE) {
                        if (openScopes == 0) return appliedCount;
                        if (--openScopes == 0 && savedCount != appliedCount) setter.invokeExact(savedCount);
                        return appliedCount;
                    }
                    if (openScopes++ == 0) {
                        savedCount = (int) getter.invokeExact();
                        appliedCount = threads;
                        if (savedCount != threads) setter.invokeExact(threads);
                    }
                    return RELEASE;
                }
            } catch (Throwable t) {
                throw new IllegalStateException("Setting " + name + " to " + threads + " failed", t);
            }
        }
    }

    private static Control find() {
        String path = System.getProperty("dev.ludovic.netlib.blas.nativeLibPath");
        String library = path != null ? path : System.getProperty("dev.ludovic.netlib.blas.nativeLib", "libblas.so.3");
        SymbolLookup lookup;
        try {
            lookup = SymbolLookup.libraryLookup(library, Arena.global());
        } catch (IllegalArgumentException | UnsupportedOperationException e) {
            LOG.fine("No native BLAS library " + library + "; BLAS threads follow its own configuration.");
            return null;
        }
        var linker = Linker.nativeLinker();
        var intToInt = FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.JAVA_INT);
        var intToVoid = FunctionDescriptor.ofVoid(ValueLayout.JAVA_INT);
        var voidToInt = FunctionDescriptor.of(ValueLayout.JAVA_INT);

        // MKL's C interface is the mixed-case name; its lower- and upper-case exports are the
        // Fortran interface, which takes a pointer. OpenBLAS built with OpenMP resets its count to
        // the calling thread's omp_get_max_threads() on every call, so a count set through OpenBLAS
        // does not last there; the calling thread's OpenMP count (omp_set_num_threads, found through
        // OpenBLAS's OpenMP runtime) is what such a build uses. Other OpenBLAS builds take the
        // reference-counted process-wide path: openblas_set_num_threads_local also sets the
        // process-wide count, and its per-thread value applies only inside OpenMP parallel regions.
        Optional<Control> control = lookup.find("MKL_Set_Num_Threads_Local")
                .map(s -> new Control("MKL thread-local threads", linker.downcallHandle(s, intToInt), null, false))
                .or(() -> openBlasOpenMp(lookup, linker)
                        ? lookup.find("omp_set_num_threads").flatMap(set -> lookup.find("omp_get_max_threads")
                                .map(get -> new Control("OpenBLAS OpenMP thread-local threads",
                                        linker.downcallHandle(set, intToVoid), linker.downcallHandle(get, voidToInt), false)))
                        : Optional.empty())
                .or(() -> lookup.find("openblas_set_num_threads").flatMap(set -> lookup.find("openblas_get_num_threads")
                        .map(get -> new Control("OpenBLAS process-wide threads",
                                linker.downcallHandle(set, intToVoid), linker.downcallHandle(get, voidToInt), true))));
        if (control.isEmpty()) {
            LOG.fine("Native BLAS library " + library + " has no thread-count setting; BLAS threads follow its own configuration.");
            return null;
        }
        LOG.fine("BLAS threads are set through " + control.get().name + " in " + library);
        return control.get();
    }

    /** Whether the library is OpenBLAS built with OpenMP ({@code openblas_get_parallel() == 2}). */
    private static boolean openBlasOpenMp(SymbolLookup lookup, Linker linker) {
        var parallel = lookup.find("openblas_get_parallel");
        if (parallel.isEmpty()) return false;
        try {
            return (int) linker.downcallHandle(parallel.get(), FunctionDescriptor.of(ValueLayout.JAVA_INT)).invokeExact() == 2;
        } catch (Throwable t) {
            return false;
        }
    }
}
