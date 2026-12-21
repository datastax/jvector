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

package io.github.jbellis.jvector.graph.disk;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ListRandomAccessByteVectorValues;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.NodeArray;
import io.github.jbellis.jvector.graph.diversity.VamanaDiversityProvider;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.util.FixedBitSet;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.TreeSet;
import java.util.stream.IntStream;

import static io.github.jbellis.jvector.graph.diversity.VamanaDiversityProvider.diversityThreshold;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * The diversity test prunes a candidate when an already-selected neighbor scores above
 * {@link VamanaDiversityProvider#diversityThreshold}. Alpha above 1 must loosen that test for negative scores
 * (DOT_PRODUCT on vectors that are not unit length) as it does for positive ones, apply unit-sphere chord distance on [0, 1] while preserving score * alpha above 1, and the graph builder's and the compactor's providers must agree.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestDiversityNegativeScores extends RandomizedTest {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final VectorSimilarityFunction DOT = VectorSimilarityFunction.DOT_PRODUCT;
    private static final float[] ALPHAS = {1.0f, 1.2f, 1.3f, 1.4f, 2.0f};

    private Path testDirectory;

    @Before
    public void setup() throws IOException {
        testDirectory = Files.createTempDirectory(getClass().getSimpleName());
    }

    @After
    public void tearDown() {
        TestUtil.deleteQuietly(testDirectory);
    }

    @Test
    public void thresholdIsUnchangedAboveUnitAndBoundedOnUnitInterval() {
        var aboveUnit = new ArrayList<>(List.of(3.0f, 1e30f, Float.MAX_VALUE, Float.POSITIVE_INFINITY));
        var unitScores = new ArrayList<>(List.of(0.0f, -0.0f, Float.MIN_VALUE, 1e-30f, 0.5f, 0.9f, 1.0f));
        for (int i = 0; i < 10_000; i++) {
            unitScores.add(getRandom().nextFloat());
            aboveUnit.add(1.0001f + getRandom().nextFloat() * 1000);
        }
        for (float alpha : ALPHAS) {
            for (float score : aboveUnit) {
                float expected = alpha == 1.0f ? score : score * alpha;
                assertEquals("score " + score + ", alpha " + alpha,
                             Float.floatToRawIntBits(expected),
                             Float.floatToRawIntBits(diversityThreshold(score, alpha)));
            }
            for (float score : unitScores) {
                float th = diversityThreshold(score, alpha);
                assertTrue("unit score " + score + ", alpha " + alpha + " -> " + th, th >= score && th <= 1.0f);
                assertEquals(th, diversityThreshold(score, alpha, VectorSimilarityFunction.COSINE), 0.0f);
            }
            assertTrue(Float.isNaN(diversityThreshold(Float.NaN, alpha)));
        }
    }

    @Test
    public void alphaAboveOneLoosensForEverySign() {
        for (int i = 0; i < 10_000; i++) {
            float score = (getRandom().nextFloat() - 0.5f) * 200;
            assertEquals(Float.floatToRawIntBits(score), Float.floatToRawIntBits(diversityThreshold(score, 1.0f)));
            float previous = score;
            for (float alpha = 1.2f; alpha <= 2.0f + 1e-6f; alpha += 0.2f) {
                float threshold = diversityThreshold(score, alpha);
                assertTrue("score " + score + ", alpha " + alpha, threshold >= previous);
                // a negative score's bar stays below 0, so a selected neighbor with a non-negative similarity to
                // the candidate prunes it at every alpha: mixed signs are decided by order, as at alpha 1
                if (score < 0) {
                    assertTrue("score " + score + ", alpha " + alpha, threshold < 0);
                }
                previous = threshold;
            }
        }
        // the issue's example: score -1.0 with alpha 1.2 gives -1.0 / 1.2, not -1.2
        assertEquals(-1.0f / 1.2f, diversityThreshold(-1.0f, 1.2f), 0.0f);
    }

    /**
     * Base (1, 0); c1 = (-2, -4) scores -0.5 against it and c2 = (-3, 2.2) scores -1.0; c1 and c2 score -0.9
     * against each other. At alpha 1 c1 makes c2 redundant (-0.9 > -1.0). At alpha 1.2 RobustPrune with
     * distance -score keeps c2 (1.2 * 0.9 = 1.08 > 1.0); the old threshold, -1.0 * 1.2 = -1.2, pruned it.
     */
    @Test
    public void alphaLoosensTheCheckForNegativeScores() throws IOException {
        var vectors = List.of(vector(1, 0), vector(-2, -4), vector(-3, 2.2f));
        assertEquals(-0.5f, DOT.compare(vectors.get(0), vectors.get(1)), 1e-6f);
        assertEquals(-1.0f, DOT.compare(vectors.get(0), vectors.get(2)), 1e-6f);
        assertEquals(-0.9f, DOT.compare(vectors.get(1), vectors.get(2)), 1e-6f);

        int[] candidates = {1, 2};
        assertEquals(List.of(1), selectWithBuilderProvider(vectors, 0, candidates, 2, 1.0f));
        assertEquals(List.of(1, 2), selectWithBuilderProvider(vectors, 0, candidates, 2, 1.2f));
        try (var index = new WrittenIndex(vectors)) {
            assertEquals(List.of(1), index.selectWithCompactorProvider(0, candidates, 2, 1.0f));
            assertEquals(List.of(1, 2), index.selectWithCompactorProvider(0, candidates, 2, 1.2f));
        }
    }

    /**
     * Three groups of long vectors 120 degrees apart: A around (-4, 0), B around 4 * (cos 60, sin 60) and C its
     * mirror. The base is A's outermost member (-4.5, 0), so every other A member scores higher than the base against
     * every B and C vector, and alpha 1 prunes all of B and C. Scores across groups are about -4 against the base and
     * -3.5 against A members, inside the alpha 1.2 margin, so alpha 1.2 keeps one bridge to B and one to C (the rest
     * of each group is pruned by its own bridge, since vectors within a group score positive). The old threshold kept
     * no edge to B or C at any alpha.
     */
    @Test
    public void alphaKeepsBridgesBetweenAnticorrelatedGroups() throws IOException {
        var vectors = new ArrayList<VectorFloat<?>>();
        vectors.add(vector(-4.5f, 0));                                   // 0: the base, in A
        for (int i = 0; i < 6; i++) {                                    // 1..6: A
            vectors.add(vector(-4 + jitter(), jitter()));
        }
        float bx = (float) (4 * Math.cos(Math.PI / 3)), by = (float) (4 * Math.sin(Math.PI / 3));
        for (int i = 0; i < 6; i++) {                                    // 7..12: B
            vectors.add(vector(bx + jitter(), by + jitter()));
        }
        for (int i = 0; i < 6; i++) {                                    // 13..18: C
            vectors.add(vector(bx + jitter(), -by + jitter()));
        }
        int[] candidates = candidatesByScore(vectors, 0);
        int maxDegree = 16;
        try (var index = new WrittenIndex(vectors)) {
            for (float alpha : new float[] {1.0f, 1.2f}) {
                var fromBuilder = selectWithBuilderProvider(vectors, 0, candidates, maxDegree, alpha);
                var fromCompactor = index.selectWithCompactorProvider(0, candidates, maxDegree, alpha);
                assertEquals("alpha " + alpha, new TreeSet<>(fromBuilder), new TreeSet<>(fromCompactor));
                var old = oldRule(vectors, 0, candidates, maxDegree, alpha);
                assertEquals("old rule, alpha " + alpha, 0, count(old, 7, 19));
                int expected = alpha == 1.0f ? 0 : 1;
                assertEquals("B at alpha " + alpha + ": " + fromBuilder, expected, count(fromBuilder, 7, 13));
                assertEquals("C at alpha " + alpha + ": " + fromBuilder, expected, count(fromBuilder, 13, 19));
                assertEquals("A at alpha " + alpha, 6, count(fromBuilder, 1, 7));
            }
        }
    }

    /** The same geometry with positive scores still behaves as before: alpha 1.2 keeps the farther candidate. */
    @Test
    public void positiveScoresKeepTheirBehavior() throws IOException {
        // scores: base-c1 0.9, base-c2 0.5, c1-c2 0.55; pruned at alpha 1 (0.55 > 0.5), kept at 1.2 (0.55 <= 0.6)
        var vectors = List.of(vector(1, 0), vector(0.8f, 0.2f), vector(0, 0.5f));
        int[] candidates = {1, 2};
        assertEquals(List.of(1), selectWithBuilderProvider(vectors, 0, candidates, 2, 1.0f));
        assertEquals(List.of(1, 2), selectWithBuilderProvider(vectors, 0, candidates, 2, 1.2f));
        try (var index = new WrittenIndex(vectors)) {
            assertEquals(List.of(1), index.selectWithCompactorProvider(0, candidates, 2, 1.0f));
            assertEquals(List.of(1, 2), index.selectWithCompactorProvider(0, candidates, 2, 1.2f));
        }
    }

    /**
     * Random vectors at three scales (unit length; lengths up to 3, which mixes signs; lengths 3 to 10, mostly
     * negative scores against a far base): both providers select the same neighbors, and on unit vectors the
     * selection matches exact chord-distance RobustPrune.
     */
    @Test
    public void providersAgreeAndUnitVectorsMatchChordRule() throws IOException {
        int n = 60;
        int dimension = 8;
        for (int scale = 0; scale < 3; scale++) {
            var vectors = new ArrayList<VectorFloat<?>>(n);
            for (int i = 0; i < n; i++) {
                vectors.add(randomVector(dimension, scale));
            }
            try (var index = new WrittenIndex(vectors)) {
                for (int base = 0; base < 10; base++) {
                    int[] candidates = candidatesByScore(vectors, base);
                    for (int maxDegree : new int[] {4, 16, n}) {
                        for (float alpha : ALPHAS) {
                            var fromBuilder = selectWithBuilderProvider(vectors, base, candidates, maxDegree, alpha);
                            var fromCompactor = index.selectWithCompactorProvider(base, candidates, maxDegree, alpha);
                            String context = "scale " + scale + ", base " + base + ", degree " + maxDegree + ", alpha " + alpha;
                            assertEquals(context, new TreeSet<>(fromBuilder), new TreeSet<>(fromCompactor));
                            if (scale == 0) {
                                assertEquals(context, new TreeSet<>(chordRule(vectors, base, candidates, maxDegree, alpha)),
                                             new TreeSet<>(fromBuilder));
                            }
                        }
                    }
                }
            }
        }
    }

    private VectorFloat<?> randomVector(int dimension, int scale) {
        float[] v = new float[dimension];
        double norm = 0;
        for (int d = 0; d < dimension; d++) {
            v[d] = (float) getRandom().nextGaussian();
            norm += v[d] * v[d];
        }
        double length = scale == 0 ? 1 : scale == 1 ? 0.1 + 2.9 * getRandom().nextDouble() : 3 + 7 * getRandom().nextDouble();
        for (int d = 0; d < dimension; d++) {
            v[d] = (float) (v[d] / Math.sqrt(norm) * length);
        }
        return vts.createFloatVector(v);
    }

    private float jitter() {
        return (getRandom().nextFloat() - 0.5f) * 0.04f;
    }

    private static long count(List<Integer> nodes, int from, int to) {
        return nodes.stream().filter(n -> n >= from && n < to).count();
    }

    private static VectorFloat<?> vector(float x, float y) {
        return vts.createFloatVector(new float[] {x, y});
    }

    private static int[] candidatesByScore(List<VectorFloat<?>> vectors, int base) {
        return IntStream.range(0, vectors.size())
                .filter(i -> i != base)
                .boxed()
                .sorted(Comparator.comparingDouble((Integer i) -> -DOT.compare(vectors.get(base), vectors.get(i))))
                .mapToInt(Integer::intValue)
                .toArray();
    }

    private static List<Integer> selectWithBuilderProvider(List<VectorFloat<?>> vectors, int base, int[] candidates,
                                                           int maxDegree, float alpha) {
        var ravv = new ListRandomAccessVectorValues(vectors, vectors.get(0).length());
        var provider = new VamanaDiversityProvider(BuildScoreProvider.randomAccessScoreProvider(ravv, DOT), alpha);
        var neighbors = new NodeArray(candidates.length);
        for (int c : candidates) {
            neighbors.addInOrder(c, DOT.compare(vectors.get(base), vectors.get(c)));
        }
        var selected = new FixedBitSet(candidates.length);
        provider.retainDiverse(neighbors, maxDegree, 0, selected);
        var result = new ArrayList<Integer>();
        for (int i = 0; i < candidates.length; i++) {
            if (selected.get(i)) {
                result.add(neighbors.getNode(i));
            }
        }
        return result;
    }

    /** Exact distance-domain RobustPrune on unit vectors (squared chord distance d^2 = 4(1 - s)). */
    private static List<Integer> chordRule(List<VectorFloat<?>> vectors, int base, int[] candidates, int maxDegree, float alpha) {
        boolean[] selected = new boolean[candidates.length];
        var result = new ArrayList<Integer>();
        for (float a = 1.0f; ; a = Math.min(alpha, a + 0.2f)) {
            for (int i = 0; i < candidates.length && result.size() < maxDegree; i++) {
                if (selected[i]) continue;
                float score = DOT.compare(vectors.get(base), vectors.get(candidates[i]));
                float threshold = a <= 1.0f ? score : score + (1.0f - 1.0f / (a * a)) * (1.0f - score);
                boolean diverse = true;
                for (int s : result) {
                    if (DOT.compare(vectors.get(candidates[i]), vectors.get(s)) > threshold) {
                        diverse = false;
                        break;
                    }
                }
                if (diverse) {
                    selected[i] = true;
                    result.add(candidates[i]);
                }
            }
            if (!(a < alpha - 1e-6f) || result.size() >= maxDegree) break;
        }
        return result;
    }

    @Test
    public void euclideanScaleInvarianceByteThresholdsAndSinglePass() {
        // EUCLIDEAN threshold must match d^2(u, c) < d^2(p, c) / alpha^2 across arbitrary coordinate scales
        for (float d2 : new float[] {1e-4f, 0.25f, 1.0f, 9.0f, 1e4f}) {
            float s = 1.0f / (1.0f + d2);
            float th = diversityThreshold(s, 1.2f, VectorSimilarityFunction.EUCLIDEAN);
            float expected = 1.0f / (1.0f + d2 / 1.44f);
            assertEquals("d2=" + d2, expected, th, 1e-6f);
        }
        // Byte DOT_PRODUCT: continuous at orthogonal score = 1.0 (dot = 0)
        var byteRavv = new ListRandomAccessByteVectorValues(List.of(), 2);
        var byteDotBsp = BuildScoreProvider.byteVectorScoreProvider(byteRavv, ByteVectorSimilarityFunction.DOT_PRODUCT);
        assertEquals(1.0f, diversityThreshold(1.0f, 1.2f, byteDotBsp), 0.0f);
        assertEquals(1.0f + 100.0f * 1.2f, diversityThreshold(101.0f, 1.2f, byteDotBsp), 1e-5f);
        assertEquals(1.0f / (1.0f + 4.0f / 1.2f), diversityThreshold(0.2f, 1.2f, byteDotBsp), 1e-6f);

        // Non-multiple alpha (1.3f) reaches 1.3f in multi-pass, and singlePass runs directly at alpha
        // Let base=(0,0), c1=(0.45f, 0), c2=(2.25f, 0): d(0,2)=2.25, d(1,2)=1.80 -> ratio = 2.25/1.80 = 1.25 (between 1.2 and 1.3!)
        var vecs = List.of(vector(0, 0), vector(0.45f, 0), vector(2.25f, 0));
        var ravv = new ListRandomAccessVectorValues(vecs, 2);
        var bsp = BuildScoreProvider.randomAccessScoreProvider(ravv, VectorSimilarityFunction.EUCLIDEAN);
        var neighbors = new NodeArray(2);
        neighbors.addInOrder(1, VectorSimilarityFunction.EUCLIDEAN.compare(vecs.get(0), vecs.get(1)));
        neighbors.addInOrder(2, VectorSimilarityFunction.EUCLIDEAN.compare(vecs.get(0), vecs.get(2)));

        for (boolean single : new boolean[] {false, true}) {
            var s12 = new FixedBitSet(2);
            new VamanaDiversityProvider(bsp, 1.2f, single).retainDiverse(neighbors, 2, 0, s12);
            assertTrue(!s12.get(1)); // ratio 1.25 > 1.2 -> pruned at 1.2

            var s13 = new FixedBitSet(2);
            new VamanaDiversityProvider(bsp, 1.3f, single).retainDiverse(neighbors, 2, 0, s13);
            assertTrue(s13.get(1)); // ratio 1.25 <= 1.3 -> kept at 1.3 (previously skipped by +0.2f step!)
        }
    }

    /** The rule before this change, `sim > score * alpha`, with the same passes as the providers. */
    private static List<Integer> oldRule(List<VectorFloat<?>> vectors, int base, int[] candidates, int maxDegree, float alpha) {
        boolean[] selected = new boolean[candidates.length];
        var result = new ArrayList<Integer>();
        for (float a = 1.0f; a <= alpha + 1E-6 && result.size() < maxDegree; a += 0.2f) {
            for (int i = 0; i < candidates.length && result.size() < maxDegree; i++) {
                if (selected[i]) continue;
                float score = DOT.compare(vectors.get(base), vectors.get(candidates[i]));
                boolean diverse = true;
                for (int s : result) {
                    if (DOT.compare(vectors.get(candidates[i]), vectors.get(s)) > score * a) {
                        diverse = false;
                        break;
                    }
                }
                if (diverse) {
                    selected[i] = true;
                    result.add(candidates[i]);
                }
            }
        }
        return result;
    }

    /** The vectors written as an on-disk index, so the compactor's provider can read them through a view. */
    private final class WrittenIndex implements AutoCloseable {
        private final List<VectorFloat<?>> vectors;
        private final SimpleMappedReader.Supplier readerSupplier;
        private final OnDiskGraphIndex graph;
        private final GraphSearcher searcher;

        WrittenIndex(List<VectorFloat<?>> vectors) throws IOException {
            this.vectors = vectors;
            var path = testDirectory.resolve("index-" + System.nanoTime());
            var ravv = new ListRandomAccessVectorValues(vectors, vectors.get(0).length());
            TestUtil.writeGraph(new TestUtil.FullyConnectedGraphIndex(0, vectors.size()), ravv, path);
            readerSupplier = new SimpleMappedReader.Supplier(path.toAbsolutePath());
            graph = OnDiskGraphIndex.load(readerSupplier);
            searcher = new GraphSearcher(graph);
        }

        List<Integer> selectWithCompactorProvider(int base, int[] candidates, int maxDegree, float alpha) {
            int dimension = vectors.get(0).length();
            int[] candSrc = new int[candidates.length];
            float[] candScore = new float[candidates.length];
            int[] order = new int[candidates.length];
            for (int i = 0; i < candidates.length; i++) {
                candScore[i] = DOT.compare(vectors.get(base), vectors.get(candidates[i]));
                order[i] = i;
            }
            var cache = new SelectedVecCache(Math.max(maxDegree, 1), dimension);
            new CompactVamanaDiversityProvider(DOT, alpha).retainDiverse(
                    candSrc, candidates, candScore, order, candidates.length, maxDegree, cache,
                    vts.createFloatVector(dimension), new GraphSearcher[] {searcher});
            var result = new ArrayList<Integer>();
            for (int j = 0; j < cache.size; j++) {
                result.add(cache.nodes[j]);
            }
            return result;
        }

        @Override
        public void close() throws IOException {
            searcher.close();
            graph.close();
            readerSupplier.close();
        }
    }
}
