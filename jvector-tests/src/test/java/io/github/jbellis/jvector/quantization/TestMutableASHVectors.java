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

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.graph.similarity.PreparedQuery;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.atomic.LongAdder;

import static org.junit.Assert.*;

@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestMutableASHVectors extends RandomizedTest {
    private static final int DIM = 64;
    private static final int PROJECTED = 32;
    /** Small pages, so a few thousand vectors span many pages and page-table growth. */
    private static final int SMALL_PAGE_BYTES = 256;
    private static final VectorSimilarityFunction DOT = VectorSimilarityFunction.DOT_PRODUCT;

    private static List<VectorFloat<?>> vectors(int n, long seed) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(seed);
        var out = new ArrayList<VectorFloat<?>>(n);
        for (int i = 0; i < n; i++) {
            float[] v = new float[DIM];
            for (int d = 0; d < DIM; d++) v[d] = (float) random.nextGaussian() + 0.3f;
            out.add(vts.createFloatVector(v));
        }
        return out;
    }

    private static AsymmetricHashing model(List<VectorFloat<?>> data, int optimizer, int bits) throws Exception {
        return AsymmetricHashing.initialize(new ListRandomAccessVectorValues(data, DIM), VectorSimilarityFunction.DOT_PRODUCT, optimizer,
                AsymmetricHashing.HEADER_BITS + PROJECTED * bits, 1, bits);
    }

    /** The model's codes for every vector, encoded one at a time, in a fixed collection. */
    private static ASHVectors fixed(AsymmetricHashing ash, List<VectorFloat<?>> data) {
        var codes = new AsymmetricHashing.QuantizedVector[data.size()];
        for (int i = 0; i < codes.length; i++) codes[i] = ash.encode(data.get(i));
        return new ASHVectors(ash, codes);
    }

    /** Component {@code j} of {@code code}, in quantization steps of one. */
    private static float component(AsymmetricHashing.QuantizedVector code, int j, int bits) {
        if (bits == 1) return (code.binaryVector[j >>> 6] >>> (j & 63) & 1L) == 0 ? -0.5f : 0.5f;
        if (AsymmetricHashing.usesFastScanProjectionCode(bits)) return AsymmetricHashing.projectionComponent(code.extraBits, 0, j, bits);
        return AsymmetricHashing.decodeOffsetBinary(AsymmetricHashing.offsetBinaryField(code.extraBits, 0, j, bits), bits);
    }

    /** Components a 1 ULP change may move, those at a rounding boundary. JDK 25 runs showed only header changes. */
    private static final int MAX_DIFFERING_COMPONENTS = 1;

    /** One unit in the last place of a half-precision header value. */
    private static float halfUlp(float value) {
        return Math.max(Math.ulp(value) * (1 << 13), 0x1p-24f);
    }

    /**
     * {@code actual} is {@code expected} up to a 1 ULP change in the encoder's FP32 sums: each component within one
     * quantization step, each half-precision header within 1 ULP. On JDK 25, C2 adds SIMD lanes in another order than
     * the interpreter and C1, so the same vector may round otherwise once the encoder is compiled.
     */
    private static void assertSameCodeWithinOneUlp(String where, AsymmetricHashing.QuantizedVector expected,
                                                   AsymmetricHashing.QuantizedVector actual, int bits) {
        assertEquals(where, expected.landmark, actual.landmark);
        float ulp = Math.max(halfUlp(expected.scale), halfUlp(actual.scale));
        assertEquals(where + " scale", expected.scale, actual.scale, ulp);
        ulp = Math.max(halfUlp(expected.offset), halfUlp(actual.offset));
        assertEquals(where + " offset", expected.offset, actual.offset, ulp);
        int differing = 0;
        for (int j = 0; j < PROJECTED; j++) {
            float e = component(expected, j, bits), a = component(actual, j, bits);
            assertEquals(where + " dim " + j, e, a, 1f);
            if (e != a) differing++;
        }
        assertTrue(where + ": " + differing + " components differ", differing <= MAX_DIFFERING_COMPONENTS);
    }

    private static long addAll(MutableASHVectors growing, List<VectorFloat<?>> data, int threads) throws Exception {
        var failure = new AtomicReference<Throwable>();
        var totalGrowth = new LongAdder();
        var list = new ArrayList<Thread>();
        for (int w = 0; w < threads; w++) {
            final int first = w;
            var t = new Thread(() -> {
                try {
                    long threadGrowth = 0;
                    for (int i = first; i < data.size(); i += threads) threadGrowth += growing.encodeAndSet(i, data.get(i));
                    totalGrowth.add(threadGrowth);
                } catch (Throwable e) { failure.compareAndSet(null, e); }
            });
            list.add(t);
            t.start();
        }
        for (var t : list) t.join();
        if (failure.get() != null) throw new AssertionError(failure.get());
        return totalGrowth.sum();
    }

    @Test
    public void concurrentlyAddedVectorsScoreBitForBitAsAFixedCollection() throws Exception {
        var data = vectors(3000, 7);
        var query = vectors(1, 99).get(0);
        for (int bits : new int[]{1, 2, 4}) {
            var ash = model(data, AsymmetricHashing.ITQ, bits);
            var encoded = fixed(ash, data);
            var growing = new MutableASHVectors(ash, SMALL_PAGE_BYTES);
            long emptyBytes = growing.ramBytesUsed();
            long reportedGrowth = addAll(growing, data, 8);
            assertEquals(data.size(), growing.count());
            assertTrue(growing.pageCount() > 10);
            assertTrue(growing.ramBytesUsed() > emptyBytes);
            assertEquals("bits=" + bits, growing.ramBytesUsed() - emptyBytes, reportedGrowth);
            // Every vector's code landed at its own ordinal, as encoding it alone gives it.
            var stored = new AsymmetricHashing.QuantizedVector[data.size()];
            for (int i = 0; i < data.size(); i++) {
                stored[i] = growing.get(i);
                assertSameCodeWithinOneUlp("bits=" + bits + " node " + i, encoded.get(i), stored[i], bits);
            }
            // The same codes in a fixed collection score bit for bit as the growing store does.
            var reference = new ASHVectors(ash, stored);

            var refScore = reference.scoreFunctionFor(query, DOT);
            var growScore = growing.scoreFunctionFor(query, DOT);
            assertEquals(refScore.dotProductBound(), growScore.dotProductBound(), 0f);
            var refSym = new ASHSymmetricScorer(reference);
            for (int i = 0; i < data.size(); i++)
                assertEquals("bits=" + bits + " node " + i, refScore.similarityTo(i), growScore.similarityTo(i), 0f);
            var provider = growing.buildScoreProvider();
            for (int a = 0; a < data.size(); a += 97) {
                var refFn = refSym.scoreFunctionFor(a);
                var growFn = provider.searchProviderFor(a).scoreFunction();
                for (int b = 0; b < data.size(); b += 13) assertEquals(refFn.similarityTo(b), growFn.similarityTo(b), 0f);
                assertEquals(refFn.supportsBatchScoring(), growFn.supportsBatchScoring());
                if (growFn.supportsBatchScoring()) {
                    int[] nodes = {0, 5, 1999, 2999, 17};
                    float[] expected = new float[nodes.length], actual = new float[nodes.length];
                    refFn.similarityTo(nodes, nodes.length, expected);
                    growFn.similarityTo(nodes, nodes.length, actual);
                    assertArrayEquals(expected, actual, 0f);
                }
            }
            // A snapshot is an ordinary fixed collection equal to the reference; a remapped one reorders.
            assertEquals(reference, growing.snapshot());
            var reordered = growing.snapshot(new int[]{2999, 0, 1500});
            assertEquals(reference.get(2999), reordered.get(0));
            assertEquals(reference.get(1500), reordered.get(2));
        }
    }

    @Test
    public void preparedQueriesScoreAsRawQueriesInBothStores() throws Exception {
        var data = vectors(2000, 31);
        var queries = vectors(5, 32).toArray(new VectorFloat<?>[0]);
        for (int bits : new int[]{1, 2, 4}) {
            var ash = model(data, AsymmetricHashing.ITQ, bits);
            var fixed = fixed(ash, data);
            var growing = new MutableASHVectors(ash, SMALL_PAGE_BYTES);
            for (int i = 0; i < data.size(); i++) growing.encodeAndSet(i, data.get(i));
            var fixedPreparer = fixed.queryPreparer();
            var growingPreparer = growing.queryPreparer();
            for (var q : queries) {
                // One query is projected as a raw query is, so its scores match exactly.
                var fixedState = fixedPreparer.newState();
                var growingState = growingPreparer.newState();
                fixedPreparer.prepare(q, fixedState);
                growingPreparer.prepare(q, growingState);
                var raw = fixed.scoreFunctionFor(q, DOT);
                var fromFixed = fixed.scoreFunctionFor(fixedState);
                var fromGrowing = growing.scoreFunctionFor(growingState);
                assertEquals(raw.dotProductBound(), fromFixed.dotProductBound(), 0f);
                for (int node = 0; node < data.size(); node += 7) {
                    assertEquals("bits " + bits, raw.similarityTo(node), fromFixed.similarityTo(node), 0f);
                    assertEquals("bits " + bits, raw.similarityTo(node), fromGrowing.similarityTo(node), 0f);
                }
            }
            // A batch is projected in one matrix multiply, which may round differently.
            var states = new PreparedQuery[queries.length];
            for (int i = 0; i < states.length; i++) states[i] = growingPreparer.newState();
            growingPreparer.prepareBatch(queries, states, queries.length);
            for (int i = 0; i < queries.length; i++) {
                var raw = fixed.scoreFunctionFor(queries[i], DOT);
                var batched = growing.scoreFunctionFor(states[i]);
                for (int node = 0; node < data.size(); node += 7) {
                    float expected = raw.similarityTo(node);
                    assertEquals("bits " + bits, expected, batched.similarityTo(node), 1e-3f * Math.max(1f, Math.abs(expected)));
                }
            }
        }
    }

    @Test
    public void aMissingVectorGetsTheZeroCodeAndScoresAtTheLandmark() throws Exception {
        var data = vectors(300, 13);
        var ash = model(data, AsymmetricHashing.ITQ, 2);
        var growing = new MutableASHVectors(ash, SMALL_PAGE_BYTES);
        for (int i = 0; i < data.size(); i++) {
            if (i == 5) growing.setZero(i);
            else growing.encodeAndSet(i, data.get(i));
        }
        var zero = AsymmetricHashing.QuantizedVector.createEmpty(ash.quantizedDim, ash.bitsPerDimension);
        assertEquals(zero, growing.get(5));
        // A missing vector scores at the landmark, a finite score, so searches order it like any other node.
        var query = data.get(9);
        float missing = growing.scoreFunctionFor(query, DOT).similarityTo(5);
        assertTrue("missing vector scored " + missing, Float.isFinite(missing));
        assertEquals(DOT.compare(query, ash.landmarks[0]), missing, 1e-4f);
        assertEquals(ash.encode(data.get(8)), growing.get(8));
        assertEquals(data.size(), growing.count());
    }

    @Test
    public void aRemappedSnapshotGivesHolesTheZeroCode() throws Exception {
        var data = vectors(300, 31);
        var ash = model(data, AsymmetricHashing.ITQ, 2);
        var store = new MutableASHVectors(ash, SMALL_PAGE_BYTES);
        for (int i = 0; i < data.size(); i++) store.encodeAndSet(i, data.get(i));
        var zeros = new MutableASHVectors(ash, SMALL_PAGE_BYTES);
        zeros.setZero(0);

        // New ordinals 1 and 3 are holes, as an OrdinalMapper reports them.
        int hole = OrdinalMapper.OMITTED;
        var snapshot = store.snapshot(new int[]{5, hole, 299, hole, 0});
        assertEquals(5, snapshot.count());
        assertEquals(store.get(5), snapshot.get(0));
        assertEquals(store.get(299), snapshot.get(2));
        assertEquals(store.get(0), snapshot.get(4));
        assertEquals(zeros.get(0), snapshot.get(1));
        assertEquals(zeros.get(0), snapshot.get(3));

        // A hole scores as a missing vector does.
        var query = vectors(1, 32).get(0);
        var expected = zeros.scoreFunctionFor(query, DOT).similarityTo(0);
        var scores = snapshot.scoreFunctionFor(query, DOT);
        assertEquals(expected, scores.similarityTo(1), 0f);
        assertEquals(expected, scores.similarityTo(3), 0f);

        // Any other ordinal outside the store is still rejected.
        assertThrows(IndexOutOfBoundsException.class, () -> store.snapshot(new int[]{-1}));
        assertThrows(IndexOutOfBoundsException.class, () -> store.snapshot(new int[]{300}));
    }

    @Test
    public void ordinalsOutsideTheSupportedRangeAreRejected() throws Exception {
        var data = vectors(300, 5);
        var store = new MutableASHVectors(model(data, AsymmetricHashing.RANDOM, 1), SMALL_PAGE_BYTES);
        for (int ordinal : new int[]{-1, Integer.MAX_VALUE}) {
            assertThrows(IndexOutOfBoundsException.class, () -> store.encodeAndSet(ordinal, data.get(0)));
            assertThrows(IndexOutOfBoundsException.class, () -> store.setZero(ordinal));
        }
        assertEquals(0, store.count());
    }

    @Test
    public void retainedByteGrowthTracksPagesAndTableExpansion() throws Exception {
        var data = vectors(64, 41);
        for (int bits : new int[]{1, 2, 4}) {
            var ash = model(data, AsymmetricHashing.ITQ, bits);
            var ashVectors = new MutableASHVectors(ash, SMALL_PAGE_BYTES);
            MutableCompressedVectors<VectorFloat<?>> vectors = ashVectors;
            int perPage = ashVectors.vectorsPerPage();
            assertTrue(perPage >= 2);

            // Initial allocation creates page 0.
            long before = vectors.ramBytesUsed();
            long singlePageGrowth = vectors.encodeAndSet(0, data.get(0));
            assertTrue(singlePageGrowth > 0);
            assertEquals(vectors.ramBytesUsed() - before, singlePageGrowth);

            // Subsequent writes in the same page and overwrites reuse storage.
            before = vectors.ramBytesUsed();
            assertEquals(0, vectors.setZero(1));
            assertEquals(0, vectors.encodeAndSet(perPage - 1, data.get(1)));
            assertEquals(0, vectors.encodeAndSet(0, data.get(2)));
            assertEquals(0, vectors.setZero(0));
            assertEquals(before, vectors.ramBytesUsed());

            // Crossing a page boundary allocates one new page.
            before = vectors.ramBytesUsed();
            long nextPageGrowth = vectors.encodeAndSet(perPage, data.get(3));
            assertEquals(singlePageGrowth, nextPageGrowth);
            assertEquals(vectors.ramBytesUsed() - before, nextPageGrowth);

            // Sparse write beyond initial 4-slot page table allocates intervening pages and expands the table.
            before = vectors.ramBytesUsed();
            long sparseGrowth = vectors.setZero(perPage * 10);
            assertTrue(sparseGrowth > 9L * singlePageGrowth);
            assertEquals(vectors.ramBytesUsed() - before, sparseGrowth);

            // Writing into an intervening page allocated by the sparse write returns zero.
            before = vectors.ramBytesUsed();
            assertEquals(0, vectors.encodeAndSet(perPage * 5, data.get(4)));
            assertEquals(0, vectors.setZero(perPage));
            assertEquals(before, vectors.ramBytesUsed());
        }
    }
}
