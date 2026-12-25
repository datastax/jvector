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
package io.github.jbellis.jvector.example.merge;

import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.Closeable;
import java.io.IOException;

/**
 * Where a merge gets its nodes' full-precision vectors: the graphs' own records, or, when those hold something else, the
 * database's table. Asked for long runs of consecutive ids, by many threads, three times over: for a sample, for the
 * scan, and for the output.
 */
interface VectorSource {
    /** For one thread. */
    interface Reader extends Closeable {
        /** Announces that {@code nodes} consecutive nodes at a time are read from here on. */
        void window(int nodes);

        void vector(int id, VectorFloat<?> out) throws IOException;
    }

    Reader reader();

    /** What a reader holds per node of its window. */
    long windowBytes();
}
