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

import io.github.jbellis.jvector.util.LinearAlgebra;

import java.util.IdentityHashMap;
import java.util.Map;

/**
 * Runs ASH training code, which takes {@link LinearAlgebra} buffers, on Java arrays, so tests keep their array
 * checks: each array is copied into a buffer of {@link LinearAlgebra#getInstance()} once (the same array always
 * maps to the same buffer, so aliasing is preserved) and every buffer is copied back into its array on close.
 * Copying back inputs too means an input a call modifies shows up as modified.
 */
final class ASHTestBuffers implements AutoCloseable {
    static final LinearAlgebra LINEAR_ALGEBRA = LinearAlgebra.getInstance();

    private final LinearAlgebra.Buffers buffers = LINEAR_ALGEBRA.buffers();
    private final Map<double[], LinearAlgebra.Doubles> wrapped = new IdentityHashMap<>();

    /** The set the buffers come from, for results a call allocates. */
    LinearAlgebra.Buffers buffers() {
        return buffers;
    }

    /** The buffer holding {@code array}, or null for null. */
    LinearAlgebra.Doubles of(double[] array) {
        if (array == null) return null;
        return wrapped.computeIfAbsent(array, buffers::doubles);
    }

    /** A copy of a result buffer, or null for null. */
    static double[] array(LinearAlgebra.Doubles buffer) {
        return buffer == null ? null : buffer.toArray();
    }

    @Override
    public void close() {
        try {
            wrapped.forEach((array, buffer) -> buffer.get(0, array, 0, array.length));
        } finally {
            buffers.close();
        }
    }
}
