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
import io.github.jbellis.jvector.disk.SimpleWriter;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.Test;

import java.io.File;
import java.lang.ref.WeakReference;
import java.lang.reflect.Field;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static io.github.jbellis.jvector.TestUtil.createRandomVectors;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

/**
 * Once its transposed copy exists, a model keeps one resident codebook layout: the original codebooks are no longer
 * pinned, and are rebuilt exactly from the transposed copy when encoding, writing or decoding needs them.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestPQCodebookLayouts extends RandomizedTest {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();

    @Test
    public void testRebuiltCodebooksAreExact() throws Exception {
        for (int[] shape : new int[][] {{48, 12}, {50, 12}, {64, 32}}) {
            int dimension = shape[0], subspaces = shape[1];
            List<VectorFloat<?>> vectors = createRandomVectors(2000, dimension);
            var pq = ProductQuantization.compute(new ListRandomAccessVectorValues(vectors, dimension), subspaces,
                                                 ProductQuantization.DEFAULT_CLUSTERS, true);
            VectorFloat<?>[] expected = deepCopy(pq.codebooks());
            List<VectorFloat<?>> sample = vectors.subList(0, 200);
            List<ByteSequence<?>> codesBefore = encodeAll(pq, sample);
            byte[] writtenBefore = write(pq);

            pq.transposedCodebooks();
            assertNull("the model no longer pins its codebooks", pinned(pq));
            forgetUnpinned(pq); // as if they were collected

            assertCodebooksEqual(expected, pq.codebooks());
            assertEquals(codesBefore, encodeAll(pq, sample));
            forgetUnpinned(pq);
            assertArrayEquals(writtenBefore, write(pq));
            forgetUnpinned(pq);
            var query = vectors.get(0);
            for (var vsf : List.of(VectorSimilarityFunction.DOT_PRODUCT, VectorSimilarityFunction.EUCLIDEAN)) {
                var fromTransposed = vts.createFloatVector(subspaces * pq.getClusterCount());
                pq.calculateCenteredPartialSums(query, vsf, fromTransposed);
                var fromCodebooks = vts.createFloatVector(subspaces * pq.getClusterCount());
                for (int m = 0; m < subspaces; m++) {
                    var codebook = pq.codebooks()[m];
                    var centered = VectorUtil.sub(query, pq.globalCentroid);
                    VectorUtil.calculatePartialSums(codebook, m, pq.subvectorSizesAndOffsets[m][0],
                            pq.getClusterCount(), centered, pq.subvectorSizesAndOffsets[m][1], vsf, fromCodebooks);
                }
                for (int i = 0; i < fromCodebooks.length(); i++) {
                    assertEquals(fromCodebooks.get(i), fromTransposed.get(i), 1e-4f * Math.max(1f, Math.abs(fromCodebooks.get(i))));
                }
            }
        }
    }

    @Test
    public void testOneResidentLayout() {
        int dimension = 64, subspaces = 16;
        var vectors = createRandomVectors(1000, dimension);
        var pq = ProductQuantization.compute(new ListRandomAccessVectorValues(vectors, dimension), subspaces,
                                             ProductQuantization.DEFAULT_CLUSTERS, false);
        long codebookBytes = (long) Float.BYTES * pq.getClusterCount() * dimension;
        long before = pq.ramBytesUsed();
        pq.transposedCodebooks();
        long after = pq.ramBytesUsed();
        assertTrue("both layouts counted: " + before + " -> " + after, after - before < codebookBytes / 2);
    }

    @Test
    public void testWriterKeepsAndCountsCodebooks() {
        int dimension = 64, subspaces = 16;
        var vectors = createRandomVectors(1000, dimension);
        var pq = ProductQuantization.compute(new ListRandomAccessVectorValues(vectors, dimension), subspaces,
                                             ProductQuantization.DEFAULT_CLUSTERS, false);
        long codebookBytes = (long) Float.BYTES * pq.getClusterCount() * dimension;
        var writer = new MutablePQVectors(pq);
        VectorFloat<?>[] kept = pq.codebooks();
        long before = writer.ramBytesUsed();
        pq.transposedCodebooks();
        assertTrue("the writer keeps the model's codebooks", kept == pq.codebooks());
        long after = writer.ramBytesUsed();
        assertTrue("codebooks kept by the writer are counted: " + before + " -> " + after,
                   after - before > codebookBytes / 2);
        writer.releaseBuildCaches();
        assertTrue(writer.ramBytesUsed() < after - codebookBytes / 2);
    }

    @Test
    public void testConcurrentEncodingWhileUnpinned() throws Exception {
        int dimension = 32, subspaces = 8;
        var vectors = createRandomVectors(1000, dimension);
        var pq = ProductQuantization.compute(new ListRandomAccessVectorValues(vectors, dimension), subspaces,
                                             ProductQuantization.DEFAULT_CLUSTERS, false);
        List<ByteSequence<?>> expected = encodeAll(pq, vectors);
        pq.transposedCodebooks();
        ExecutorService pool = Executors.newFixedThreadPool(4);
        try {
            List<Future<List<ByteSequence<?>>>> results = new ArrayList<>();
            for (int t = 0; t < 4; t++) {
                results.add(pool.submit(() -> encodeAll(pq, vectors)));
            }
            for (int i = 0; i < 20; i++) forgetUnpinned(pq);
            for (var result : results) {
                assertEquals(expected, result.get());
            }
        } finally {
            pool.shutdownNow();
        }
    }

    private static List<ByteSequence<?>> encodeAll(ProductQuantization pq, List<VectorFloat<?>> vectors) {
        var codes = new ArrayList<ByteSequence<?>>();
        for (var v : vectors) codes.add(pq.encode(v));
        return codes;
    }

    private static byte[] write(ProductQuantization pq) throws Exception {
        var file = File.createTempFile("pqlayout", ".pq");
        try {
            try (var writer = new SimpleWriter(file.toPath())) {
                pq.write(writer);
            }
            return Files.readAllBytes(file.toPath());
        } finally {
            file.delete();
        }
    }

    private static VectorFloat<?>[] deepCopy(VectorFloat<?>[] codebooks) {
        var copy = new VectorFloat<?>[codebooks.length];
        for (int m = 0; m < codebooks.length; m++) copy[m] = codebooks[m].copy();
        return copy;
    }

    private static void assertCodebooksEqual(VectorFloat<?>[] expected, VectorFloat<?>[] actual) {
        assertEquals(expected.length, actual.length);
        for (int m = 0; m < expected.length; m++) {
            assertEquals(expected[m].length(), actual[m].length());
            for (int i = 0; i < expected[m].length(); i++) {
                assertEquals(Float.floatToRawIntBits(expected[m].get(i)), Float.floatToRawIntBits(actual[m].get(i)));
            }
        }
    }

    private static Object pinned(ProductQuantization pq) throws Exception {
        Field f = ProductQuantization.class.getDeclaredField("codebooks");
        f.setAccessible(true);
        return f.get(pq);
    }

    private static void forgetUnpinned(ProductQuantization pq) {
        try {
            Field f = ProductQuantization.class.getDeclaredField("unpinnedCodebooks");
            f.setAccessible(true);
            f.set(pq, new WeakReference<VectorFloat<?>[]>(null));
        } catch (ReflectiveOperationException e) {
            throw new AssertionError(e);
        }
    }
}
