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

import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import jdk.incubator.vector.FloatVector;

/**
 * Vectorization provider that uses on-heap arrays and SIMD operations through Panama SIMD API.
 */
public class PanamaVectorizationProvider extends VectorizationProvider
{
    static {
        System.setProperty("jdk.incubator.vector.VECTOR_ACCESS_OOB_CHECK", "0");
    }

    private final VectorUtilSupport vectorUtilSupport;
    private final VectorTypeSupport vectorTypeSupport;

    public PanamaVectorizationProvider() {
        this.vectorUtilSupport = vectorUtilSupport();
        LOG.info("Preferred f32 species is " + FloatVector.SPECIES_PREFERRED.vectorBitSize());
        this.vectorTypeSupport = new ArrayVectorProvider();
    }

    /**
     * On JDK 22 and later, the support in the native module (Panama22VectorUtilSupport) when it is present: it adds
     * aligned off-heap PQ decoding and uses no native code. Otherwise this module's support.
     */
    private static VectorUtilSupport vectorUtilSupport() {
        if (Runtime.version().feature() >= 22) {
            try {
                return (VectorUtilSupport) Class.forName("io.github.jbellis.jvector.vector.Panama22VectorUtilSupport")
                        .getDeclaredConstructor().newInstance();
            } catch (ClassNotFoundException absent) {
                // No native module on the class path: use this module's support.
            } catch (ReflectiveOperationException | LinkageError e) {
                LOG.warning("Panama22VectorUtilSupport is present but failed to load, so PQ decoding uses heap rows: " + e);
            }
        }
        return new PanamaVectorUtilSupport();
    }

    @Override
    public VectorUtilSupport getVectorUtilSupport() {
        return vectorUtilSupport;
    }

    @Override
    public VectorTypeSupport getVectorTypeSupport() {
        return vectorTypeSupport;
    }
}
