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

import io.github.jbellis.jvector.disk.ReaderSupplier;
import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/** Graphs in files of their own, loaded to be merged. */
final class OpenGraphs implements AutoCloseable {
    private final List<ReaderSupplier> readers = new ArrayList<>();
    final List<OnDiskGraphIndex> graphs = new ArrayList<>();
    final List<MergeSource> sources = new ArrayList<>();

    OpenGraphs(List<Path> paths) throws IOException {
        for (var path : paths) {
            readers.add(ReaderSupplierFactory.open(path));
            graphs.add(OnDiskGraphIndex.load(readers.get(readers.size() - 1)));
            sources.add(MergeSource.of(graphs.get(graphs.size() - 1)).withFile(path));
        }
    }

    @Override
    public void close() throws IOException {
        for (var g : graphs) g.close();
        for (var r : readers) r.close();
    }
}
