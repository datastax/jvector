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

import java.util.Arrays;

/**
 * In how many of its nearest cells a node looks for new edges: {@link MergeOptions#probes}, or more in an output that is
 * smaller than most. Its cells have fewer nodes than they would if it were merged by itself, so it takes more of them for
 * as many comparisons.
 */
final class Probes {
    /** More would cost a node that is far from any other more than its edges are worth. */
    private static final int MOST = 16;

    private final int[] of; // by output
    /** The largest number. */
    final int most;

    Probes(Selection selection, MergeOptions options) {
        of = new int[selection.outputs];
        double cells = options.cells(selection.typicalNodes());
        for (int o = 0; o < of.length; o++) {
            of[o] = (int) Math.min(MOST, Math.round(options.probes * Math.max(1, cells / options.cells(selection.nodes(o)))));
        }
        most = Arrays.stream(of).max().getAsInt();
    }

    int of(int output) {
        return of[output];
    }
}
