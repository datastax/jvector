/*
 * Copyright IBM Corp.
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
import io.github.jbellis.jvector.disk.ByteBufferIndexWriter;
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.disk.SimpleWriter;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.CompactionContext;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.management.GraphIndexBuilderConfig;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.Test;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ForkJoinPool;

import static io.github.jbellis.jvector.TestUtil.createRandomVectors;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertSame;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

/**
 * Tests {@link RemappedPQVectors} and, through it, everything {@link PQVectors} offers.
 * <p>
 * Almost every test uses a mapper that does something: it reverses the order, leaves holes ({@code OMITTED}),
 * and gives the view a different size than its source. Under an identity mapper a view and its source cannot be
 * told apart, so a bug in the translation would go unnoticed.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestRemappedPQVectors extends RandomizedTest {

    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final int OMITTED = OrdinalMapper.OMITTED;
    private static final int DIM = 4;
    private static final int CLUSTERS = 4;

    // =======================================================================
    // Helpers
    // =======================================================================

    /** Build a PQVectors over {@code n} random 4-D vectors using a small cluster count. */
    private static PQVectors buildSource(int n) {
        List<VectorFloat<?>> vectors = createRandomVectors(n, DIM);
        ListRandomAccessVectorValues ravv = new ListRandomAccessVectorValues(vectors, DIM);
        ProductQuantization pq = ProductQuantization.compute(ravv, 2, CLUSTERS, false);
        return (PQVectors) pq.encodeAll(ravv);
    }

    private static PQVectors buildSource(ProductQuantization pq, ListRandomAccessVectorValues ravv, boolean mutable) {
        if (!mutable) {
            return (PQVectors) pq.encodeAll(ravv);
        }
        MutablePQVectors pqv = new MutablePQVectors(pq);
        for (int i = 0; i < ravv.size(); i++) {
            pqv.encodeAndSet(i, ravv.getVector(i));
        }
        return pqv;
    }

    private VectorFloat<?> randomQuery(int dim) {
        return io.github.jbellis.jvector.TestUtil.randomVector(getRandom(), dim);
    }

    /**
     * A MapMapper from an array of old ordinals, one per new ordinal; OMITTED marks a hole. The last entry must not
     * be a hole, because a MapMapper's size is its highest mapped new ordinal plus one.
     */
    private static OrdinalMapper mapperOf(int... newToOld) {
        assertNotEquals("a MapMapper cannot end in a hole", OMITTED, newToOld[newToOld.length - 1]);
        Map<Integer, Integer> oldToNew = new HashMap<>();
        for (int newOrdinal = 0; newOrdinal < newToOld.length; newOrdinal++) {
            if (newToOld[newOrdinal] != OMITTED) {
                assertNull("old ordinal mapped twice", oldToNew.put(newToOld[newOrdinal], newOrdinal));
            }
        }
        return new OrdinalMapper.MapMapper(oldToNew);
    }

    /** New ordinal i sees old ordinal {@code sourceCount - 1 - i}: same size, no holes, every position changes. */
    private static int[] reversedMapping(int sourceCount) {
        int[] m = new int[sourceCount];
        for (int i = 0; i < sourceCount; i++) {
            m[i] = sourceCount - 1 - i;
        }
        return m;
    }

    /**
     * The mapping most tests use: two leading holes, then the source reversed with a hole at every seventh position
     * (the last entry, old ordinal 0, is never a hole). The view is larger than the source, and each old ordinal
     * appears at most once.
     */
    private static int[] scrambledMapping(int sourceCount) {
        int[] m = new int[sourceCount + 2];
        m[0] = OMITTED;
        m[1] = OMITTED;
        for (int i = 0; i < sourceCount; i++) {
            boolean hole = i % 7 == 3 && i != sourceCount - 1;
            m[i + 2] = hole ? OMITTED : sourceCount - 1 - i;
        }
        return m;
    }

    /**
     * The vectors a view over {@code mapping} must be equivalent to, built by copying codes by hand and so
     * independent of the view's code: holes are zero codes.
     */
    private static PQVectors materialize(PQVectors source, int[] mapping) {
        int sc = source.getCompressor().getSubspaceCount();
        ByteSequence<?> chunk = vts.createByteSequence(Math.max(1, mapping.length) * sc);
        chunk.zero();
        for (int i = 0; i < mapping.length; i++) {
            if (mapping[i] != OMITTED) {
                chunk.copyFrom(source.get(mapping[i]), 0, i * sc, sc);
            }
        }
        return new ImmutablePQVectors(source.getCompressor(), new ByteSequence<?>[] {chunk}, mapping.length, mapping.length);
    }

    private static void assertZeroCode(PQVectors pqv, int ordinal) {
        var code = pqv.get(ordinal);
        for (int b = 0; b < code.length(); b++) {
            assertEquals("byte " + b + " of ordinal " + ordinal, 0, code.get(b));
        }
    }

    /** Every new ordinal reads the code of its old ordinal (a zero code for a hole) through get, getChunk and getOffsetInChunk. */
    private static void assertViewMatches(PQVectors source, RemappedPQVectors view, int[] mapping) {
        int sc = source.getCompressor().getSubspaceCount();
        assertEquals(mapping.length, view.count());
        for (int i = 0; i < mapping.length; i++) {
            ByteSequence<?> viaChunk = view.getChunk(i).slice(view.getOffsetInChunk(i), sc);
            if (mapping[i] == OMITTED) {
                assertZeroCode(view, i);
                for (int b = 0; b < sc; b++) {
                    assertEquals("hole " + i + " via getChunk, byte " + b, 0, viaChunk.get(b));
                }
            } else {
                assertEquals("get at new ordinal " + i, source.get(mapping[i]), view.get(i));
                assertEquals("getChunk/getOffsetInChunk at new ordinal " + i, source.get(mapping[i]), viaChunk);
            }
        }
    }

    private static PQVectors writeAndLoad(PQVectors pqv) throws Exception {
        File tmp = File.createTempFile("remapped-pq", ".cv");
        try {
            try (SimpleWriter writer = new SimpleWriter(tmp.toPath())) {
                pqv.write(writer);
            }
            try (SimpleMappedReader.Supplier rs = new SimpleMappedReader.Supplier(tmp.toPath())) {
                return PQVectors.load(rs.get(), 0);
            }
        } finally {
            tmp.delete();
        }
    }

    private static ByteBuffer serialize(PQVectors vectors, int version) throws IOException {
        var out = ByteBufferIndexWriter.create(1 << 20, false);
        vectors.write(out, version);
        return out.getWrittenData();
    }

    // -----------------------------------------------------------------------
    // count / get
    // -----------------------------------------------------------------------

    @Test
    public void testCountAndGetWithScrambledMapper() {
        PQVectors source = buildSource(20);
        int[] mapping = scrambledMapping(20);
        assertViewMatches(source, source.remap(mapperOf(mapping)), mapping);
    }

    @Test
    public void testCountAndGetWithReversedMapper() {
        PQVectors source = buildSource(10);
        int[] mapping = reversedMapping(10);
        assertViewMatches(source, source.remap(mapperOf(mapping)), mapping);
    }

    @Test
    public void testCountAndGetWithMapMapper() {
        // source has 5 vectors; we expose only 3 of them in a different order
        PQVectors source = buildSource(5);

        // new ordinal 0 -> old 4, 1 -> old 2, 2 -> old 0
        Map<Integer, Integer> oldToNew = new HashMap<>();
        oldToNew.put(4, 0);
        oldToNew.put(2, 1);
        oldToNew.put(0, 2);
        RemappedPQVectors remapped = source.remap(new OrdinalMapper.MapMapper(oldToNew));

        assertViewMatches(source, remapped, new int[] {4, 2, 0});
    }

    @Test
    public void testCountAndGetWithIdentityMapperIsASanityCheck() {
        // the one test that uses the identity mapper: a view that changes nothing must change nothing
        PQVectors source = buildSource(10);
        assertViewMatches(source, source.remap(new OrdinalMapper.IdentityMapper(9)),
                          new int[] {0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    }

    @Test
    public void testGetOutOfBoundsThrows() {
        PQVectors source = buildSource(5);
        int[] mapping = scrambledMapping(5);
        RemappedPQVectors remapped = source.remap(mapperOf(mapping));

        // outside the view, even though the source has vectors there and the mapper has an entry for them
        assertThrows(IndexOutOfBoundsException.class, () -> remapped.get(-1));
        assertThrows(IndexOutOfBoundsException.class, () -> remapped.get(mapping.length));
        assertThrows(IndexOutOfBoundsException.class, () -> remapped.getChunk(-1));
        assertThrows(IndexOutOfBoundsException.class, () -> remapped.getChunk(mapping.length));
        assertThrows(IndexOutOfBoundsException.class, () -> remapped.getOffsetInChunk(-1));
        assertThrows(IndexOutOfBoundsException.class, () -> remapped.getOffsetInChunk(mapping.length));
    }

    // -----------------------------------------------------------------------
    // remap() factory on PQVectors
    // -----------------------------------------------------------------------

    @Test
    public void testRemapFactoryMethod() {
        PQVectors source = buildSource(8);
        int[] mapping = scrambledMapping(8);
        RemappedPQVectors remapped = source.remap(mapperOf(mapping));

        assertSame(source.getCompressor(), remapped.getCompressor());
        PQVectors expected = materialize(source, mapping);
        assertEquals(expected, remapped);
        assertEquals(expected.hashCode(), remapped.hashCode());
    }

    // -----------------------------------------------------------------------
    // equals / hashCode
    // -----------------------------------------------------------------------

    @Test
    public void testEqualsAgainstEquivalentVectors() {
        PQVectors source = buildSource(6);
        int[] mapping = scrambledMapping(6);
        RemappedPQVectors remapped = source.remap(mapperOf(mapping));
        PQVectors expected = materialize(source, mapping);

        assertEquals(expected, remapped);
        assertEquals(remapped, expected);
        assertEquals(expected.hashCode(), remapped.hashCode());
        // a view of a different size is never equal to its source
        assertNotEquals(source, remapped);
        assertNotEquals(remapped, source);
    }

    @Test
    public void testEqualsRemappedSubset() {
        // Two remapped views over the same source with the same mapping must be equal to each other.
        PQVectors source = buildSource(6);
        int[] mapping = scrambledMapping(6);
        RemappedPQVectors r1 = source.remap(mapperOf(mapping));
        RemappedPQVectors r2 = source.remap(mapperOf(mapping.clone()));

        assertEquals(r1, r2);
        assertEquals(r1.hashCode(), r2.hashCode());
    }

    @Test
    public void testEqualsRejectsOtherTypesAndMismatches() {
        PQVectors source = buildSource(6);
        int[] mapping = scrambledMapping(6);
        RemappedPQVectors view = source.remap(mapperOf(mapping));

        assertEquals(view, view);
        assertNotEquals(null, view);
        assertNotEquals("not PQVectors", view);

        // different number of vectors
        RemappedPQVectors shorter = source.remap(mapperOf(Arrays.copyOf(mapping, mapping.length - 1)));
        assertNotEquals(view, shorter);
        assertNotEquals(shorter, view);

        // different model (and so different codes) with the same number of vectors
        PQVectors other = buildSource(mapping.length);
        assertFalse(view.equals(other));
        assertFalse(other.equals(view));
    }

    @Test
    public void testEqualsDetectsDifferentCodes() {
        PQVectors source = buildSource(6);
        int[] base = reversedMapping(6);
        int a = -1, b = -1;
        for (int i = 0; i < 6 && a < 0; i++) {
            for (int j = i + 1; j < 6; j++) {
                if (!source.get(base[i]).equals(source.get(base[j]))) {
                    a = i;
                    b = j;
                    break;
                }
            }
        }
        assumeTrue("all random codes happen to be equal", a >= 0);

        int[] swapped = base.clone();
        swapped[a] = base[b];
        swapped[b] = base[a];
        RemappedPQVectors baseView = source.remap(mapperOf(base));
        RemappedPQVectors swappedView = source.remap(mapperOf(swapped));

        assertNotEquals(baseView, swappedView);
        assertNotEquals(materialize(source, base), swappedView);
        assertNotEquals(swappedView, materialize(source, base));
        assertEquals(materialize(source, swapped), swappedView);
    }

    @Test
    public void testEqualsAndHashCodeTreatHolesAsZeroCodes() {
        PQVectors source = buildSource(4);
        // holes at 1 and 4 read as zero codes, so the view equals vectors whose codes there really are zero
        int[] mapping = {3, OMITTED, 0, 2, OMITTED, 1};
        RemappedPQVectors view = source.remap(mapperOf(mapping));
        PQVectors expected = materialize(source, mapping);

        assertZeroCode(expected, 1);
        assertEquals(expected, view);
        assertEquals(view, expected);
        assertEquals(expected.hashCode(), view.hashCode());
    }

    // -----------------------------------------------------------------------
    // score functions
    // -----------------------------------------------------------------------

    @Test
    public void testScoreFunctionsMatchSourceThroughScrambledMapper() {
        PQVectors source = buildSource(10);
        int[] mapping = scrambledMapping(10);
        assertScoringMatches(source, source.remap(mapperOf(mapping)), mapping, DIM, "scrambled");
    }

    @Test
    public void testScoreFunctionReordersCorrectly() {
        // Remap so that new ordinal i sees old ordinal (n-1-i), i.e. reverse order.
        PQVectors source = buildSource(6);
        int n = source.count();
        Map<Integer, Integer> oldToNew = new HashMap<>();
        for (int old = 0; old < n; old++) {
            oldToNew.put(old, n - 1 - old);
        }
        RemappedPQVectors remapped = source.remap(new OrdinalMapper.MapMapper(oldToNew));
        VectorFloat<?> query = randomQuery(DIM);

        var srcFn = source.scoreFunctionFor(query, VectorSimilarityFunction.DOT_PRODUCT);
        var remFn = remapped.scoreFunctionFor(query, VectorSimilarityFunction.DOT_PRODUCT);
        for (int newOrd = 0; newOrd < n; newOrd++) {
            int oldOrd = n - 1 - newOrd;
            assertEquals("reversed mapping at new=" + newOrd,
                    srcFn.similarityTo(oldOrd), remFn.similarityTo(newOrd), 1e-6f);
        }
    }

    @Test
    public void testScoreFunctionsWithHoles() {
        PQVectors source = buildSource(5);
        RemappedPQVectors remapped = source.remap(
                new OrdinalMapper.MapMapper(Map.of(0, 0, 1, 1, 3, 3, 4, 4)));
        VectorFloat<?> query = randomQuery(DIM);

        var srcFn = source.scoreFunctionFor(query, VectorSimilarityFunction.EUCLIDEAN);
        var remFn = remapped.scoreFunctionFor(query, VectorSimilarityFunction.EUCLIDEAN);
        for (int i : new int[] {0, 1, 3, 4}) {
            assertEquals(srcFn.similarityTo(i), remFn.similarityTo(i), 1e-6f);
        }
        // scoring a hole must not throw
        remFn.similarityTo(2);
    }

    // -----------------------------------------------------------------------
    // write / load round-trip
    // -----------------------------------------------------------------------

    @Test
    public void testWriteAndLoad() throws Exception {
        PQVectors source = buildSource(20);
        int[] mapping = scrambledMapping(20);
        RemappedPQVectors remapped = source.remap(mapperOf(mapping));

        PQVectors loaded = writeAndLoad(remapped);
        assertEquals(mapping.length, loaded.count());
        assertEquals(remapped, loaded);
        assertEquals(materialize(source, mapping), loaded);
    }

    @Test
    public void testWriteAndLoadReorderedSubset() throws Exception {
        PQVectors source = buildSource(10);
        // Expose only even-indexed source vectors, in reversed order
        Map<Integer, Integer> oldToNew = new HashMap<>();
        int newOrd = 0;
        for (int old = 8; old >= 0; old -= 2) {
            oldToNew.put(old, newOrd++);
        }
        RemappedPQVectors remapped = source.remap(new OrdinalMapper.MapMapper(oldToNew));

        PQVectors loaded = writeAndLoad(remapped);
        assertEquals(remapped.count(), loaded.count());
        assertEquals(remapped, loaded);
        assertEquals(materialize(source, new int[] {8, 6, 4, 2, 0}), loaded);
    }

    // -----------------------------------------------------------------------
    // holes (OMITTED ordinals)
    // -----------------------------------------------------------------------

    @Test
    public void testHolesInMapMapperAreZeroFilled() throws Exception {
        PQVectors source = buildSource(5);
        // old node 2 was deleted; survivors keep their positions
        RemappedPQVectors remapped = source.remap(
                new OrdinalMapper.MapMapper(Map.of(0, 0, 1, 1, 3, 3, 4, 4)));

        assertEquals(5, remapped.count());
        assertEquals(source.get(1), remapped.get(1));
        assertEquals(source.get(3), remapped.get(3));
        assertZeroCode(remapped, 2);

        // equals / hashCode must not throw and must be consistent
        assertEquals(remapped, remapped);
        assertEquals(remapped.hashCode(), remapped.hashCode());
        // the hole reads as zeros, so the view differs from the source unless its vector 2 is also all zeros
        boolean sourceCodeIsZero = true;
        for (int b = 0; b < source.get(2).length(); b++) {
            sourceCodeIsZero &= source.get(2).get(b) == 0;
        }
        if (!sourceCodeIsZero) {
            assertNotEquals(source, remapped);
        }

        PQVectors loaded = writeAndLoad(remapped);
        assertEquals(5, loaded.count());
        assertEquals(remapped, loaded);
        assertZeroCode(loaded, 2);
    }

    @Test
    public void testOffsetMapperWriteAndLoad() throws Exception {
        PQVectors source = buildSource(4);
        // new ordinals 0..2 are holes, 3..6 map to old 0..3
        RemappedPQVectors remapped = source.remap(new OrdinalMapper.OffsetMapper(3, 4));

        assertEquals(7, remapped.count());
        for (int i = 0; i < 3; i++) {
            assertZeroCode(remapped, i);
        }
        for (int i = 0; i < 4; i++) {
            assertEquals(source.get(i), remapped.get(i + 3));
        }

        PQVectors loaded = writeAndLoad(remapped);
        assertEquals(remapped, loaded);
    }

    // -----------------------------------------------------------------------
    // view of a view
    // -----------------------------------------------------------------------

    @Test
    public void testRemapOfRemappedView() throws Exception {
        PQVectors source = buildSource(6);
        int n = source.count();
        Map<Integer, Integer> reverse = new HashMap<>();
        for (int old = 0; old < n; old++) {
            reverse.put(old, n - 1 - old);
        }
        // reversing twice gives back the original order
        RemappedPQVectors twice = source.remap(new OrdinalMapper.MapMapper(reverse))
                                        .remap(new OrdinalMapper.MapMapper(reverse));

        assertEquals(n, twice.count());
        for (int i = 0; i < n; i++) {
            assertEquals(source.get(i), twice.get(i));
        }
        assertEquals(source, twice);
        assertEquals(source.hashCode(), twice.hashCode());

        VectorFloat<?> query = randomQuery(DIM);
        for (VectorSimilarityFunction vsf : VectorSimilarityFunction.values()) {
            var srcFn = source.scoreFunctionFor(query, vsf);
            var twiceFn = twice.scoreFunctionFor(query, vsf);
            var srcPre = source.precomputedScoreFunctionFor(query, vsf);
            var twicePre = twice.precomputedScoreFunctionFor(query, vsf);
            for (int i = 0; i < n; i++) {
                assertEquals(srcFn.similarityTo(i), twiceFn.similarityTo(i), 1e-6f);
                assertEquals(srcPre.similarityTo(i), twicePre.similarityTo(i), 1e-6f);
            }
        }

        assertEquals(source, writeAndLoad(twice));
    }

    @Test
    public void testRemapOfRemappedViewWithHoles() throws Exception {
        PQVectors source = buildSource(4);
        // first view: shift by 2 (new 0,1 are holes, new 2..5 -> old 0..3)
        RemappedPQVectors first = source.remap(new OrdinalMapper.OffsetMapper(2, 4));
        // second view: shift by 1 again (new 0 is a hole, new 1..6 -> first 0..5)
        RemappedPQVectors second = first.remap(new OrdinalMapper.OffsetMapper(1, first.count()));

        assertEquals(7, second.count());
        assertZeroCode(second, 0);
        assertZeroCode(second, 1);
        assertZeroCode(second, 2);
        for (int i = 0; i < 4; i++) {
            assertEquals(source.get(i), second.get(i + 3));
        }

        VectorFloat<?> query = randomQuery(DIM);
        var srcFn = source.scoreFunctionFor(query, VectorSimilarityFunction.EUCLIDEAN);
        var secondFn = second.scoreFunctionFor(query, VectorSimilarityFunction.EUCLIDEAN);
        for (int i = 0; i < 4; i++) {
            assertEquals(srcFn.similarityTo(i), secondFn.similarityTo(i + 3), 1e-6f);
        }

        assertEquals(second, writeAndLoad(second));
    }

    @Test
    public void testViewOfViewScoringAndDecodeMatchesSource() {
        final int n = 40;
        List<VectorFloat<?>> vectors = createRandomVectors(n, DIM);
        var ravv = new ListRandomAccessVectorValues(vectors, DIM);
        var pq = ProductQuantization.compute(ravv, 2, CLUSTERS, true);
        PQVectors source = buildSource(pq, ravv, true);

        int[] outerMapping = scrambledMapping(n);
        RemappedPQVectors outer = source.remap(mapperOf(outerMapping));
        // the inner view maps onto the outer view, whose ordinals include holes
        int[] innerMapping = scrambledMapping(outer.count());
        RemappedPQVectors inner = outer.remap(mapperOf(innerMapping));

        // composed mapping, from the inner view straight to the source: a hole in either view is a hole
        int[] composed = new int[innerMapping.length];
        for (int i = 0; i < composed.length; i++) {
            composed[i] = innerMapping[i] == OMITTED ? OMITTED : outerMapping[innerMapping[i]];
        }
        assertViewMatches(source, inner, composed);
        assertScoringMatches(source, inner, composed, DIM, "view of view");
        assertDecodeForBuildMatches(source, inner, composed, DIM, "view of view");
        assertEquals(materialize(source, composed), inner);
    }

    // -----------------------------------------------------------------------
    // mappers pointing outside the source
    // -----------------------------------------------------------------------

    @Test
    public void testMapperOutOfSourceRangeThrows() {
        PQVectors source = buildSource(5);
        // valid, valid, exactly source.count() (the boundary), valid, beyond the end
        RemappedPQVectors remapped = source.remap(mapperOf(3, 1, 5, 0, 7));

        assertEquals(source.get(3), remapped.get(0));
        assertEquals(source.get(1), remapped.get(1));
        assertEquals(source.get(0), remapped.get(3));
        // 5 == source.count() must be rejected by the view's own check
        for (int bad : new int[] {2, 4}) {
            var ex1 = assertThrows(IndexOutOfBoundsException.class, () -> remapped.get(bad));
            assertTrue(ex1.getMessage(), ex1.getMessage().contains("Mapped vector"));
            var ex2 = assertThrows(IndexOutOfBoundsException.class, () -> remapped.getChunk(bad));
            assertTrue(ex2.getMessage(), ex2.getMessage().contains("Mapped vector"));
            var ex3 = assertThrows(IndexOutOfBoundsException.class, () -> remapped.getOffsetInChunk(bad));
            assertTrue(ex3.getMessage(), ex3.getMessage().contains("Mapped vector"));
        }
    }

    @Test
    public void testMapMapperPointingOutsideSourceThrows() {
        PQVectors source = buildSource(5);
        // new 0 -> old 1500, which does not exist in the source
        RemappedPQVectors remapped = source.remap(new OrdinalMapper.MapMapper(Map.of(1500, 0)));

        assertThrows(IndexOutOfBoundsException.class, () -> remapped.get(0));
    }

    // -----------------------------------------------------------------------
    // batched write crossing batch boundaries
    // -----------------------------------------------------------------------

    @Test
    public void testWriteAcrossBatchBoundaries() throws Exception {
        PQVectors source = buildSource(5);
        int subspaces = source.getCompressor().getSubspaceCount();
        // write() batches ~1 MiB of codes, so this view spans several batches and ends on a partial one
        int batchSize = Math.max(1, (1 << 20) / subspaces);
        int offset = 2 * batchSize + 3;
        RemappedPQVectors remapped = source.remap(new OrdinalMapper.OffsetMapper(offset, 5));
        assertEquals(offset + 5, remapped.count());

        PQVectors loaded = writeAndLoad(remapped);
        assertEquals(remapped.count(), loaded.count());
        for (int i : new int[] {0, batchSize - 1, batchSize, 2 * batchSize, offset - 1}) {
            assertZeroCode(loaded, i);
        }
        for (int i = 0; i < 5; i++) {
            assertEquals(source.get(i), loaded.get(offset + i));
        }
    }

    @Test
    public void testWriteAcrossBatchBoundariesWithReorderedCodes() throws Exception {
        // a 7-vector source in reverse order, spread over ~3 batches: old i -> new (6 - i) * step + 3, holes between
        PQVectors source = buildSource(7);
        int subspaces = source.getCompressor().getSubspaceCount();
        int batchSize = Math.max(1, (1 << 20) / subspaces);
        int step = batchSize / 2 + 1;
        int[] mapping = new int[6 * step + 4];
        Arrays.fill(mapping, OMITTED);
        for (int old = 0; old < 7; old++) {
            mapping[(6 - old) * step + 3] = old;
        }
        RemappedPQVectors view = source.remap(mapperOf(mapping));

        PQVectors loaded = writeAndLoad(view);
        assertEquals(mapping.length, loaded.count());
        for (int old = 0; old < 7; old++) {
            assertEquals("old ordinal " + old, source.get(old), loaded.get((6 - old) * step + 3));
        }
        for (int hole : new int[] {0, 1, 2, 4, batchSize - 1, batchSize, batchSize + 1, 2 * batchSize,
                                   3 * batchSize, mapping.length - 2}) {
            assertEquals("expected a hole at " + hole, OMITTED, mapping[hole]);
            assertZeroCode(loaded, hole);
        }
        assertEquals(materialize(source, mapping), loaded);
    }

    // -----------------------------------------------------------------------
    // growing (mutable) source
    // -----------------------------------------------------------------------

    @Test
    public void testScoreFunctionSeesVectorsAddedToMutableSourceAfterCreation() {
        List<VectorFloat<?>> vectors = createRandomVectors(20, DIM);
        ListRandomAccessVectorValues ravv = new ListRandomAccessVectorValues(vectors, DIM);
        ProductQuantization pq = ProductQuantization.compute(ravv, 2, CLUSTERS, false);
        MutablePQVectors source = new MutablePQVectors(pq);
        for (int i = 0; i < 10; i++) {
            source.encodeAndSet(i, vectors.get(i));
        }

        // the view is reversed and claims 20 vectors; the source has only 10, and grows
        RemappedPQVectors view = source.remap(mapperOf(reversedMapping(20)));
        VectorFloat<?> query = randomQuery(DIM);
        var scoreFn = view.scoreFunctionFor(query, VectorSimilarityFunction.EUCLIDEAN);
        var precomputedFn = view.precomputedScoreFunctionFor(query, VectorSimilarityFunction.EUCLIDEAN);
        var diversityFn = view.diversityFunctionFor(10, VectorSimilarityFunction.EUCLIDEAN); // old ordinal 9

        // new ordinal 4 is old ordinal 15, which does not exist yet
        assertThrows(IndexOutOfBoundsException.class, () -> scoreFn.similarityTo(4));

        // added after the score functions were created
        source.encodeAndSet(15, vectors.get(15));

        var sourceFn = source.scoreFunctionFor(query, VectorSimilarityFunction.EUCLIDEAN);
        assertEquals(sourceFn.similarityTo(15), scoreFn.similarityTo(4), 1e-6f);
        assertEquals(sourceFn.similarityTo(15), precomputedFn.similarityTo(4), 1e-6f);
        assertEquals(source.diversityFunctionFor(9, VectorSimilarityFunction.EUCLIDEAN).similarityTo(15),
                     diversityFn.similarityTo(4), 1e-6f);
    }

    // =======================================================================
    // Everything PQVectors offers, exercised through a remapped view
    // =======================================================================

    private interface Body {
        void run() throws Exception;
    }

    private static void withPairScoring(String mode, Body body) throws Exception {
        var config = GraphIndexBuilderConfig.getInstance();
        String original = config.getPqPairScoring();
        config.setPqPairScoring(mode);
        try {
            body.run();
        } finally {
            config.setPqPairScoring(original);
        }
    }

    private enum DiversityPath { TABLE, DECODER, PAIR_KERNEL }

    /**
     * Builds sources of the given shape (centred or not, immutable and mutable) and checks that a view with holes
     * and reversed order scores, decodes and releases caches like its source does.
     */
    private void runScoringCases(int dimension, int subspaces, DiversityPath path) {
        final int n = 60;
        for (boolean center : new boolean[] {false, true}) {
            for (boolean mutable : new boolean[] {false, true}) {
                String label = "dim=" + dimension + " subspaces=" + subspaces + " center=" + center + " mutable=" + mutable;
                List<VectorFloat<?>> vectors = createRandomVectors(n, dimension);
                var ravv = new ListRandomAccessVectorValues(vectors, dimension);
                var pq = ProductQuantization.compute(ravv, subspaces, 32, center);
                PQVectors source = buildSource(pq, ravv, mutable);
                int[] mapping = scrambledMapping(n);
                RemappedPQVectors view = source.remap(mapperOf(mapping));

                assertScoringMatches(source, view, mapping, dimension, label);
                assertDiversityPath(pq, view, path, label);
                assertDecodeForBuildMatches(source, view, mapping, dimension, label);

                // dropping the build caches must not change any result
                view.releaseBuildCaches();
                assertScoringMatches(source, view, mapping, dimension, label + " after releaseBuildCaches");
                assertDiversityPath(pq, view, path, label + " after releaseBuildCaches");
            }
        }
    }

    private static void assertDiversityPath(ProductQuantization pq, RemappedPQVectors view, DiversityPath path, String label) {
        for (var vsf : VectorSimilarityFunction.values()) {
            switch (path) {
                case TABLE:
                    assertTrue(label, pq.scoresPairsByTable());
                    assertNotNull(label + " " + vsf, view.pairTable(vsf));
                    break;
                case DECODER:
                    assertFalse(label, pq.scoresPairsByTable());
                    assertNull(label, view.pairTable(vsf));
                    assertNotNull(label + " " + vsf, view.diversityDecoder(vsf));
                    break;
                case PAIR_KERNEL:
                    assertFalse(label, pq.scoresPairsByTable());
                    assertNull(label, view.pairTable(vsf));
                    if (!VectorUtil.pqDecodeSupported(2)) {
                        assertNull(label + " " + vsf, view.diversityDecoder(vsf));
                    }
                    break;
            }
        }
    }

    /**
     * Every score the view gives for new ordinal i equals the source's for {@code mapping[i]}; a hole scores as a
     * zero code and must not throw.
     */
    private void assertScoringMatches(PQVectors source, RemappedPQVectors view, int[] mapping, int dimension, String label) {
        VectorFloat<?> query = randomQuery(dimension);
        for (var vsf : VectorSimilarityFunction.values()) {
            var srcFn = source.scoreFunctionFor(query, vsf);
            var viewFn = view.scoreFunctionFor(query, vsf);
            var srcPre = source.precomputedScoreFunctionFor(query, vsf);
            var viewPre = view.precomputedScoreFunctionFor(query, vsf);
            for (int i = 0; i < mapping.length; i++) {
                if (mapping[i] == OMITTED) {
                    viewFn.similarityTo(i);
                    viewPre.similarityTo(i);
                    continue;
                }
                assertEquals(label + " scoreFunctionFor " + vsf + " " + i,
                             srcFn.similarityTo(mapping[i]), viewFn.similarityTo(i), 1e-5f);
                assertEquals(label + " precomputedScoreFunctionFor " + vsf + " " + i,
                             srcPre.similarityTo(mapping[i]), viewPre.similarityTo(i), 1e-5f);
            }
            viewPre.release();
            assertTrue(viewPre.isReleased());
            srcPre.release();

            // A diversity function may be reused by the thread's next call, so each is used before the next is made.
            view.beginDiversityPrune();
            for (int node1 = 0; node1 < mapping.length; node1++) {
                if (mapping[node1] == OMITTED) {
                    var fn = view.diversityFunctionFor(node1, vsf);
                    for (int node2 = 0; node2 < mapping.length; node2++) fn.similarityTo(node2);
                    continue;
                }
                for (int node2 = 0; node2 < mapping.length; node2++) {
                    if (mapping[node2] == OMITTED) {
                        view.diversityFunctionFor(node1, vsf).similarityTo(node2);
                        continue;
                    }
                    float expected = source.diversityFunctionFor(mapping[node1], vsf).similarityTo(mapping[node2]);
                    float actual = view.diversityFunctionFor(node1, vsf).similarityTo(node2);
                    assertEquals(label + " diversityFunctionFor " + vsf + " " + node1 + "," + node2, expected, actual, 1e-5f);
                }
            }
        }
    }

    private static void assertDecodeForBuildMatches(PQVectors source, RemappedPQVectors view, int[] mapping, int dimension, String label) {
        var expected = vts.createFloatVector(dimension);
        var actual = vts.createFloatVector(dimension);
        for (int i = 0; i < mapping.length; i++) {
            view.decodeForBuild(i, actual);
            if (mapping[i] == OMITTED) continue; // decodes the zero code without throwing
            source.decodeForBuild(mapping[i], expected);
            for (int d = 0; d < dimension; d++) {
                assertEquals(label + " decodeForBuild " + i + " dim " + d, expected.get(d), actual.get(d), 0f);
            }
        }
    }

    // -----------------------------------------------------------------------
    // diversity scoring: each of the three PQVectors strategies
    // -----------------------------------------------------------------------

    @Test
    public void testScoringThroughCentroidPairTable() throws Exception {
        // 16-float subspaces, with table scoring chosen: diversity reads the centroid-pair table
        withPairScoring("table", () -> runScoringCases(64, 4, DiversityPath.TABLE));
    }

    @Test
    public void testScoringThroughDiversityDecoder() throws Exception {
        assumeTrue("provider decodes 8-float subspaces", VectorUtil.pqDecodeSupported(8));
        // 8-float subspaces, with direct scoring chosen: diversity decodes each vector once per prune
        withPairScoring("direct", () -> runScoringCases(128, 16, DiversityPath.DECODER));
    }

    @Test
    public void testScoringThroughPairKernel() throws Exception {
        // 2-float subspaces have no decoder, so with direct scoring chosen diversity uses the pair kernel
        withPairScoring("direct", () -> runScoringCases(32, 16, DiversityPath.PAIR_KERNEL));
    }

    @Test
    public void testScoringWithAutoPairScoring() throws Exception {
        withPairScoring("auto", () -> {
            // wide and narrow subspaces, whichever strategy the provider picks for them
            for (int[] shape : new int[][] {{64, 4}, {128, 16}, {32, 16}}) {
                final int dimension = shape[0], subspaces = shape[1], n = 60;
                List<VectorFloat<?>> vectors = createRandomVectors(n, dimension);
                var ravv = new ListRandomAccessVectorValues(vectors, dimension);
                var pq = ProductQuantization.compute(ravv, subspaces, 32, true);
                PQVectors source = buildSource(pq, ravv, false);
                int[] mapping = scrambledMapping(n);
                assertScoringMatches(source, source.remap(mapperOf(mapping)), mapping, dimension,
                                     "auto dim=" + dimension + " subspaces=" + subspaces);
            }
        });
    }

    // -----------------------------------------------------------------------
    // build-time helpers
    // -----------------------------------------------------------------------

    @Test
    public void testMaxReconstructedNormAndDotProductBoundMatchSource() {
        PQVectors source = buildSource(10);
        RemappedPQVectors view = source.remap(mapperOf(scrambledMapping(10)));

        assertEquals(source.maxReconstructedNorm(), view.maxReconstructedNorm(), 0f);

        VectorFloat<?> query = randomQuery(DIM);
        var srcFn = source.precomputedScoreFunctionFor(query, VectorSimilarityFunction.DOT_PRODUCT);
        var viewFn = view.precomputedScoreFunctionFor(query, VectorSimilarityFunction.DOT_PRODUCT);
        assertEquals(srcFn.dotProductBound(), viewFn.dotProductBound(), 0f);
        srcFn.release();
        viewFn.release();
    }

    @Test
    public void testBeginDiversityPruneAndReleaseBuildCachesOnFreshView() {
        PQVectors source = buildSource(5);
        RemappedPQVectors view = source.remap(mapperOf(reversedMapping(5)));
        // nothing built yet: both must be harmless, and repeatable
        view.beginDiversityPrune();
        view.releaseBuildCaches();
        view.releaseBuildCaches();
        // new 1 -> old 3, new 3 -> old 1
        assertEquals(source.diversityFunctionFor(3, VectorSimilarityFunction.EUCLIDEAN).similarityTo(1),
                     view.diversityFunctionFor(1, VectorSimilarityFunction.EUCLIDEAN).similarityTo(3), 1e-6f);
    }

    // -----------------------------------------------------------------------
    // simple accessors
    // -----------------------------------------------------------------------

    @Test
    public void testSizesCompressorAndToString() {
        PQVectors source = buildSource(6);
        RemappedPQVectors view = source.remap(mapperOf(5, 4, OMITTED, 0));

        assertSame(source.getCompressor(), view.getCompressor());
        assertEquals(source.getOriginalSize(), view.getOriginalSize());
        assertEquals(DIM * Float.BYTES, view.getOriginalSize());
        assertEquals(source.getCompressedSize(), view.getCompressedSize());
        assertNull(view.similarityFunction());
        assertEquals(1024, view.sidecarVectorsPerChunk());
        assertEquals(4, view.count());
        assertTrue(view.toString(), view.toString().contains("count=4"));
    }

    @Test
    public void testRamBytesUsedIsNotLessThanSource() {
        PQVectors source = buildSource(6);
        RemappedPQVectors view = source.remap(mapperOf(scrambledMapping(6)));
        assertTrue(view.ramBytesUsed() > 0);
        assertTrue(view.ramBytesUsed() >= source.ramBytesUsed());
    }

    // -----------------------------------------------------------------------
    // serialization
    // -----------------------------------------------------------------------

    @Test
    public void testViewWritesSameBytesAsEquivalentVectorsAtEveryVersion() throws Exception {
        PQVectors source = buildSource(2500);
        int[] mapping = scrambledMapping(2500);
        RemappedPQVectors view = source.remap(mapperOf(mapping));
        PQVectors expected = materialize(source, mapping);
        for (int version = 2; version <= OnDiskGraphIndex.CURRENT_VERSION; version++) {
            assertEquals("version " + version, serialize(expected, version), serialize(view, version));
        }
    }

    @Test
    public void testWriteWithDefaultVersionMatchesCurrentVersion() throws Exception {
        RemappedPQVectors view = buildSource(10).remap(mapperOf(scrambledMapping(10)));

        var out = ByteBufferIndexWriter.create(1 << 16, false);
        view.write(out);
        assertEquals(serialize(view, OnDiskGraphIndex.CURRENT_VERSION), out.getWrittenData());
    }

    @Test
    public void testWriteRejectsUnsupportedVersion() {
        RemappedPQVectors view = buildSource(5).remap(mapperOf(scrambledMapping(5)));
        var out = ByteBufferIndexWriter.create(1 << 16, false);
        assertThrows(IllegalArgumentException.class, () -> view.write(out, OnDiskGraphIndex.CURRENT_VERSION + 1));
        assertEquals("nothing may be written for a rejected version", 0, out.bytesWritten());
    }

    @Test
    public void testWriteAndLoadViewOfMutableSource() throws Exception {
        List<VectorFloat<?>> vectors = createRandomVectors(30, DIM);
        var ravv = new ListRandomAccessVectorValues(vectors, DIM);
        var pq = ProductQuantization.compute(ravv, 2, CLUSTERS, true);
        PQVectors source = buildSource(pq, ravv, true);
        int[] mapping = scrambledMapping(30);
        RemappedPQVectors view = source.remap(mapperOf(mapping));

        PQVectors loaded = writeAndLoad(view);
        assertEquals(view.count(), loaded.count());
        assertEquals(view, loaded);
        assertEquals(view.hashCode(), loaded.hashCode());
        for (int i = 0; i < mapping.length; i++) {
            if (mapping[i] == OMITTED) {
                assertZeroCode(loaded, i);
            } else {
                assertEquals(source.get(mapping[i]), loaded.get(i));
            }
        }
    }

    // -----------------------------------------------------------------------
    // compaction and sidecar entry points
    // -----------------------------------------------------------------------

    private static CompactionContext compactionContext(int version) {
        return new CompactionContext(List.of(), null, List.of(), null, DIM, 0, ForkJoinPool.commonPool(), 1, 1, version);
    }

    @Test
    public void testCreateCompactionStrategy() {
        RemappedPQVectors view = buildSource(5).remap(mapperOf(scrambledMapping(5)));
        assertNotNull(view.createCompactionStrategy(compactionContext(OnDiskGraphIndex.CURRENT_VERSION)));
        assertNotNull(view.createCompactionStrategy(compactionContext(2)));
    }

    @Test
    public void testCreateCompactionStrategyRejectsAnisotropicModelBeforeVersion3() {
        List<VectorFloat<?>> vectors = createRandomVectors(100, DIM);
        var ravv = new ListRandomAccessVectorValues(vectors, DIM);
        var pq = ProductQuantization.compute(ravv, 2, CLUSTERS, false, 0.2f);
        RemappedPQVectors view = ((PQVectors) pq.encodeAll(ravv)).remap(mapperOf(scrambledMapping(100)));

        assertThrows(IllegalArgumentException.class, () -> view.createCompactionStrategy(compactionContext(2)));
        assertNotNull(view.createCompactionStrategy(compactionContext(3)));
        assertNotNull(view.createCompactionStrategy(compactionContext(OnDiskGraphIndex.CURRENT_VERSION)));
    }

    @Test
    @SuppressWarnings("deprecation")
    public void testWriteSidecarHeader() throws Exception {
        RemappedPQVectors view = buildSource(6).remap(mapperOf(scrambledMapping(6)));
        ProductQuantization pq = view.getCompressor();

        for (int version : new int[] {2, 3, OnDiskGraphIndex.CURRENT_VERSION}) {
            var expected = ByteBufferIndexWriter.create(1 << 16, false);
            pq.write(expected, version);
            expected.writeInt(42);
            expected.writeInt(pq.getSubspaceCount());

            var actual = ByteBufferIndexWriter.create(1 << 16, false);
            view.writeSidecarHeader(actual, pq, 42, version);
            assertEquals("version " + version, expected.getWrittenData(), actual.getWrittenData());
        }

        // the three-argument form writes at the current version
        var current = ByteBufferIndexWriter.create(1 << 16, false);
        view.writeSidecarHeader(current, pq, 7);
        var currentExpected = ByteBufferIndexWriter.create(1 << 16, false);
        view.writeSidecarHeader(currentExpected, pq, 7, OnDiskGraphIndex.CURRENT_VERSION);
        assertEquals(currentExpected.getWrittenData(), current.getWrittenData());
    }

    @Test
    public void testWriteSidecarHeaderRejectsOtherCompressors() {
        RemappedPQVectors view = buildSource(5).remap(mapperOf(scrambledMapping(5)));
        var out = ByteBufferIndexWriter.create(1 << 16, false);
        assertThrows(IllegalArgumentException.class,
                     () -> view.writeSidecarHeader(out, new BinaryQuantization(DIM), 5, OnDiskGraphIndex.CURRENT_VERSION));
        assertEquals(0, out.bytesWritten());
    }
}
