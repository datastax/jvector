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

package io.github.jbellis.jvector.graph.disk.merge;

import io.github.jbellis.jvector.annotations.Experimental;

/** Watches a {@link GraphMerger}. */
@Experimental
public interface MergeMonitor {
    /**
     * Called on the merging thread as a stage advances, and at least once when it ends, with {@code done} equal to
     * {@code total}.
     *
     * @param stage a short name, for people to read; the stages may change from version to version
     * @param done  how many of the stage's {@code total} nodes are done
     */
    default void progress(String stage, long done, long total) {
    }
}
