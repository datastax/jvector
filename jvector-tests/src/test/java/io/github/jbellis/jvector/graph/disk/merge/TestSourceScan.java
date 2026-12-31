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

import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.AfterClass;
import org.junit.BeforeClass;
import org.junit.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Random;
import java.util.stream.IntStream;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class TestSourceScan {
    static final int DIM = 32, N = 6000, FIRST = 3500;
    static Path dir;
    static List<Path> paths;
    private static OpenGraphs open;
    /** The live nodes of two sources that have only such. */
    static final List<MergeOutput> ALL = List.of(MergeOutput.to(Path.of("")));
    /** The graphs of {@link #paths}. */
    static List<MergeSource> sources;
    static final List<VectorFloat<?>> vectors = new ArrayList<>();

    @BeforeClass
    public static void buildSources() throws Exception {
        vectors.clear();
        Random r = new Random(3);
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        float[][] centers = new float[40][DIM];
        for (float[] c : centers) for (int d = 0; d < DIM; d++) c[d] = (float) r.nextGaussian();
        for (int i = 0; i < N; i++) {
            float[] v = new float[DIM], c = centers[r.nextInt(centers.length)];
            for (int d = 0; d < DIM; d++) v[d] = c[d] + 0.6f * (float) r.nextGaussian();
            var vector = vts.createFloatVector(v);
            VectorUtil.l2normalize(vector);
            vectors.add(vector);
        }
        dir = Files.createTempDirectory("scan");
        paths = List.of(dir.resolve("a"), dir.resolve("b"));
        for (int s = 0; s < 2; s++) {
            var ravv = new ListRandomAccessVectorValues(vectors.subList(s == 0 ? 0 : FIRST, s == 0 ? FIRST : N), DIM);
            try (var b = new GraphIndexBuilder(ravv, VectorSimilarityFunction.DOT_PRODUCT, 16, 60, 1.2f, 1.2f, true)) {
                OnDiskGraphIndex.write(b.build(ravv), ravv, paths.get(s));
            }
        }
        open = new OpenGraphs(paths);
        sources = open.sources;
    }

    @AfterClass
    public static void deleteSources() throws Exception {
        open.close();
        for (Path p : paths) Files.delete(p);
        Files.delete(dir);
    }

    static byte[] code(Training training, int id) {
        byte[] code = new byte[training.codes.bytes()];
        training.codes.encode(vectors.get(id), code, 0);
        return code;
    }

    @Test
    public void scanHoldsEveryNodesCodeAndEdgesAndOrdersByKey() throws Exception {
        var options = new MergeOptions();
        options.trainingVectors = 2000;
        options.cells = 32;
        Path file = dir.resolve("scan");
        try (var disk = new Disk(4); var workers = new Workers("w", 6); var merged = new MergeSources(disk, sources)) {
            var selection = new Selection(merged, ALL);
            assertEquals(N, selection.nodes);
            var layout = new MergeLayout(N, merged.degree, DIM + 16, 700, 64, 4);
            var training = Training.train(merged, selection, VectorSimilarityFunction.DOT_PRODUCT, options, workers);
            var scan = SourceScan.run(merged, selection, training, layout, new UpperLayers(merged, selection, new Probes(selection, options), layout), file, disk, workers);

            byte[] records = Files.readAllBytes(file);
            assertEquals((long) N * layout.scanBytes, records.length);
            for (int s = 0; s < 2; s++) {
                int base = s == 0 ? 0 : FIRST;
                try (var rs = ReaderSupplierFactory.open(paths.get(s)); var g = OnDiskGraphIndex.load(rs); var view = g.getView()) {
                    for (int i = 0; i < g.size(0); i++) {
                        int id = base + i, at = id * layout.scanBytes;
                        assertArrayEquals(code(training, id), java.util.Arrays.copyOfRange(records, at, at + DIM + 16));
                        var it = view.getNeighborsIterator(0, i);
                        assertEquals(it.size(), MergeLayout.getInt(records, at + layout.scanDegree));
                        for (int e = 0; it.hasNext(); e++) {
                            assertEquals(base + it.nextInt(), MergeLayout.getInt(records, at + layout.scanDegree + 4 + 4 * e));
                        }
                    }
                }
            }

            // The four nearest cells of every node, by comparing all centroids.
            assertEquals(32, training.clusters.count);
            var centroids = new Int8Rows(32, DIM);
            for (int c = 0; c < 32; c++) training.clusters.centroid(c, centroids, c);
            int[] cellOf = new int[N];
            for (int id = 0; id < N; id++) {
                var one = new Int8Rows(1, DIM);
                one.set(0, code(training, id), 0);
                float[] d = new float[32];
                centroids.distances(one, 0, 32, d);
                Integer[] near = IntStream.range(0, 32).boxed().toArray(Integer[]::new);
                java.util.Arrays.sort(near, Comparator.comparingDouble(c -> d[c]));
                cellOf[id] = near[0];
                for (int p = 1; p < 4; p++) assertEquals((int) near[p], MergeLayout.getInt(records, id * layout.scanBytes + layout.scanNear + 4 * p - 4));
            }
            // The order: by cell, then graph, then id.
            Integer[] expected = IntStream.range(0, N).boxed().toArray(Integer[]::new);
            java.util.Arrays.sort(expected, Comparator.<Integer>comparingInt(id -> cellOf[id]).thenComparingInt(id -> id));
            assertArrayEquals(java.util.Arrays.stream(expected).mapToInt(x -> x).toArray(), scan.ordinalAt);
            for (int p = 0; p < N; p++) {
                int id = scan.ordinalAt[p], graph = id < FIRST ? 0 : 1;
                assertEquals(p, scan.positionOf[id]);
                assertEquals(cellOf[id], scan.cells.cellOf(p));
                assertTrue(p >= scan.cells.start(cellOf[id], graph) && p < scan.cells.end(cellOf[id], graph));
            }

            // Clustering must do its job: a node's nearest neighbour in the other graph is usually in one of its four cells.
            int found = 0;
            for (int id = 0; id < 500; id++) {
                int best = FIRST;
                for (int v = FIRST; v < N; v++) {
                    if (VectorUtil.dotProduct(vectors.get(id), vectors.get(v)) > VectorUtil.dotProduct(vectors.get(id), vectors.get(best))) best = v;
                }
                boolean near = cellOf[id] == cellOf[best];
                for (int p = 1; p < 4; p++) near |= cellOf[best] == MergeLayout.getInt(records, id * layout.scanBytes + layout.scanNear + 4 * p - 4);
                if (near) found++;
            }
            assertTrue("only " + found + " of 500", found > 400);

            var mean = ((Int8Codes) training.codes).quantization.mean();
            int central = 0;
            for (int id = 0; id < N; id++) {
                if (VectorUtil.squareL2Distance(vectors.get(id), mean) < VectorUtil.squareL2Distance(vectors.get(central), mean)) central = id;
            }
            assertEquals(VectorUtil.squareL2Distance(vectors.get(central), mean), VectorUtil.squareL2Distance(vectors.get(scan.central(0)), mean), 0.01f);
        }
        Files.delete(file);
    }
}
