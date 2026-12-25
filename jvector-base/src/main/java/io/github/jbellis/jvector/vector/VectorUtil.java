/*
 * All changes to the original code are Copyright DataStax, Inc.
 *
 * Please see the included license file for details.
 */

/*
 * Original license:
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.jbellis.jvector.vector;

import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.nio.ByteOrder;
import java.util.List;

/** Utilities for computations with numeric arrays */
public final class VectorUtil {

  private static final VectorUtilSupport impl =
      VectorizationProvider.getInstance().getVectorUtilSupport();

  private VectorUtil() {}

  /**
   * Returns the vector dot product of the two vectors.
   *
   * @throws IllegalArgumentException if the vectors' dimensions differ.
   */
  public static float dotProduct(VectorFloat<?> a, VectorFloat<?> b) {
    if (a.length() != b.length()) {
      throw new IllegalArgumentException("vector dimensions differ: " + a.length() + "!=" + b.length());
    }
    float r = impl.dotProduct(a, b);
    assert Float.isFinite(r) : String.format("dotProduct(%s, %s) = %s", a, b, r);
    return r;
  }

  public static float dotProduct(VectorFloat<?> a, int aoffset, VectorFloat<?> b, int boffset, int length) {
    //This check impacts FLOPS
    /*if ( length > Math.min(a.length - aoffset, b.length - boffset) ) {
      throw new IllegalArgumentException("length must be less than the vectors remaining space at the given offsets: a(" +
              (a.length - aoffset) + "), b(" + (b.length - boffset) + "), length(" + length + ")");
    }*/
    float r = impl.dotProduct(a, aoffset, b, boffset, length);
    assert Float.isFinite(r) : String.format("dotProduct(%s, %s) = %s", a, b, r);
    return r;
  }

  /**
   * Returns the cosine similarity between the two vectors.
   *
   * @throws IllegalArgumentException if the vectors' dimensions differ.
   */
  public static float cosine(VectorFloat<?> a, VectorFloat<?> b) {
    if (a.length() != b.length()) {
      throw new IllegalArgumentException("vector dimensions differ: " + a.length() + "!=" + b.length());
    }
    float r = impl.cosine(a, b);
    assert Float.isFinite(r) : String.format("cosine(%s, %s) = %s", a, b, r);
    return r;
  }

  /**
   * Returns the sum of squared differences of the two vectors.
   *
   * @throws IllegalArgumentException if the vectors' dimensions differ.
   */
  public static float squareL2Distance(VectorFloat<?> a, VectorFloat<?> b) {
    if (a.length() != b.length()) {
      throw new IllegalArgumentException("vector dimensions differ: " + a.length() + "!=" + b.length());
    }
    float r = impl.squareDistance(a, b);
    assert Float.isFinite(r) : String.format("squareDistance(%s, %s) = %s", a, b, r);
    return r;
  }

  /**
   * Returns the sum of squared differences of the two vectors, or subvectors, of the given length.
   */
  public static float squareL2Distance(VectorFloat<?> a, int aoffset, VectorFloat<?> b, int boffset, int length) {
    float r = impl.squareDistance(a, aoffset, b, boffset, length);
    assert Float.isFinite(r);
    return r;
  }

  /**
   * Computes {@code dotProduct(q, targets[i])} into {@code results[i]} for each {@code i < count}, with the same
   * result for each pair as the two-argument method; implementations may score several targets in one pass.
   *
   * @throws IllegalArgumentException if a target's dimension differs from the query's.
   */
  public static void dotProduct(VectorFloat<?> q, VectorFloat<?>[] targets, int count, float[] results) {
    checkBulkLengths(q, targets, count, results);
    impl.dotProduct(q, targets, count, results);
  }

  /** The bulk form of {@link #cosine(VectorFloat, VectorFloat)}; see {@link #dotProduct(VectorFloat, VectorFloat[], int, float[])}. */
  public static void cosine(VectorFloat<?> q, VectorFloat<?>[] targets, int count, float[] results) {
    checkBulkLengths(q, targets, count, results);
    impl.cosine(q, targets, count, results);
  }

  /** The bulk form of {@link #squareL2Distance(VectorFloat, VectorFloat)}; see {@link #dotProduct(VectorFloat, VectorFloat[], int, float[])}. */
  public static void squareL2Distance(VectorFloat<?> q, VectorFloat<?>[] targets, int count, float[] results) {
    checkBulkLengths(q, targets, count, results);
    impl.squareDistance(q, targets, count, results);
  }

  private static void checkBulkLengths(VectorFloat<?> q, VectorFloat<?>[] targets, int count, float[] results) {
    if (count > targets.length || count > results.length) {
      throw new IllegalArgumentException("count " + count + " exceeds targets (" + targets.length + ") or results (" + results.length + ")");
    }
    int length = q.length();
    for (int i = 0; i < count; i++) {
      if (targets[i].length() != length) {
        throw new IllegalArgumentException("vector dimensions differ: " + length + "!=" + targets[i].length());
      }
    }
  }

  /**
   * Whether the provider scores vectors stored at native addresses: the methods below that take a {@code long}
   * address. When it does not, those methods throw {@link UnsupportedOperationException}.
   */
  public static boolean supportsInPlaceScoring() {
    return impl.supportsInPlaceScoring();
  }

  /**
   * Returns the dot product of {@code a} and the {@code a.length()} floats stored at native address {@code b} in
   * {@code bOrder}, with no alignment required; the caller keeps them readable for the call.
   *
   * @throws IllegalArgumentException if {@code b} is not positive.
   */
  public static float dotProduct(VectorFloat<?> a, long b, ByteOrder bOrder) {
    checkAddress(b);
    float r = impl.dotProduct(a, b, bOrder);
    assert Float.isFinite(r) : String.format("dotProduct(%s, %s) = %s", a, b, r);
    return r;
  }

  /** {@link #dotProduct(VectorFloat, int, VectorFloat, int, int)} with the second vector stored at native address {@code b}. */
  public static float dotProduct(VectorFloat<?> a, int aoffset, long b, ByteOrder bOrder, int length) {
    checkAddress(b);
    float r = impl.dotProduct(a, aoffset, b, bOrder, length);
    assert Float.isFinite(r) : String.format("dotProduct(%s, %s) = %s", a, b, r);
    return r;
  }

  /** {@link #cosine(VectorFloat, VectorFloat)} with the second vector stored at native address {@code b}; see {@link #dotProduct(VectorFloat, long, ByteOrder)}. */
  public static float cosine(VectorFloat<?> a, long b, ByteOrder bOrder) {
    checkAddress(b);
    float r = impl.cosine(a, b, bOrder);
    assert Float.isFinite(r) : String.format("cosine(%s, %s) = %s", a, b, r);
    return r;
  }

  /** {@link #squareL2Distance(VectorFloat, VectorFloat)} with the second vector stored at native address {@code b}; see {@link #dotProduct(VectorFloat, long, ByteOrder)}. */
  public static float squareL2Distance(VectorFloat<?> a, long b, ByteOrder bOrder) {
    checkAddress(b);
    float r = impl.squareDistance(a, b, bOrder);
    assert Float.isFinite(r) : String.format("squareDistance(%s, %s) = %s", a, b, r);
    return r;
  }

  /** {@link #squareL2Distance(VectorFloat, int, VectorFloat, int, int)} with the second vector stored at native address {@code b}. */
  public static float squareL2Distance(VectorFloat<?> a, int aoffset, long b, ByteOrder bOrder, int length) {
    checkAddress(b);
    float r = impl.squareDistance(a, aoffset, b, bOrder, length);
    assert Float.isFinite(r);
    return r;
  }

  /**
   * Returns the dot product of the {@code length} floats stored at native addresses {@code a} and {@code b}, both in
   * {@code order}, with no alignment required: two vectors of one store, both read in place. The caller keeps them
   * readable for the call.
   *
   * @throws IllegalArgumentException if {@code a} or {@code b} is not positive.
   */
  public static float dotProduct(long a, long b, ByteOrder order, int length) {
    checkAddress(a);
    checkAddress(b);
    float r = impl.dotProduct(a, b, order, length);
    assert Float.isFinite(r) : String.format("dotProduct(%s, %s) = %s", a, b, r);
    return r;
  }

  /** {@link #cosine(VectorFloat, VectorFloat)} of two vectors stored in place; see {@link #dotProduct(long, long, ByteOrder, int)}. */
  public static float cosine(long a, long b, ByteOrder order, int length) {
    checkAddress(a);
    checkAddress(b);
    float r = impl.cosine(a, b, order, length);
    assert Float.isFinite(r) : String.format("cosine(%s, %s) = %s", a, b, r);
    return r;
  }

  /** {@link #squareL2Distance(VectorFloat, VectorFloat)} of two vectors stored in place; see {@link #dotProduct(long, long, ByteOrder, int)}. */
  public static float squareL2Distance(long a, long b, ByteOrder order, int length) {
    checkAddress(a);
    checkAddress(b);
    float r = impl.squareDistance(a, b, order, length);
    assert Float.isFinite(r) : String.format("squareDistance(%s, %s) = %s", a, b, r);
    return r;
  }

  /**
   * The bulk form of {@link #dotProduct(VectorFloat, long, ByteOrder)}: {@code results[i]} receives the dot product of
   * {@code q} and the vector stored at {@code targets[i]}, for each {@code i < count}. A target of 0 or less is
   * skipped and its result left unchanged, for the caller to score another way.
   */
  public static void dotProduct(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
    checkBulkLengths(targets, count, results);
    impl.dotProduct(q, targets, targetOrder, count, results);
  }

  /** The bulk form of {@link #cosine(VectorFloat, long, ByteOrder)}; see {@link #dotProduct(VectorFloat, long[], ByteOrder, int, float[])}. */
  public static void cosine(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
    checkBulkLengths(targets, count, results);
    impl.cosine(q, targets, targetOrder, count, results);
  }

  /** The bulk form of {@link #squareL2Distance(VectorFloat, long, ByteOrder)}; see {@link #dotProduct(VectorFloat, long[], ByteOrder, int, float[])}. */
  public static void squareL2Distance(VectorFloat<?> q, long[] targets, ByteOrder targetOrder, int count, float[] results) {
    checkBulkLengths(targets, count, results);
    impl.squareDistance(q, targets, targetOrder, count, results);
  }

  // Address 0 is null; a negative one is never a stored vector's.
  private static void checkAddress(long address) {
    if (address <= 0) {
      throw new IllegalArgumentException("not a stored vector's address: " + address);
    }
  }

  private static void checkBulkLengths(long[] targets, int count, float[] results) {
    if (count < 0 || count > targets.length || count > results.length) {
      throw new IllegalArgumentException("count " + count + " exceeds targets (" + targets.length + ") or results (" + results.length + ")");
    }
  }

  /**
   * Tries a bulk closest-centroid operation by squared L2 distance. Returns -1
   * when unsupported, allowing callers to retain their existing Java scan.
   * Equal distances retain the first centroid. No distance array is allocated.
   * Callers must supply finite centroids; with assertions enabled, the selected distance is checked.
   * Unlike the callers' fallback loops, which assert every distance, this does not fail when finite
   * inputs overflow to an infinite distance for a centroid that is not selected.
   */
  public static int tryClosestCentroid(VectorFloat<?> point, int pointOffset,
                                    VectorFloat<?> centroids, int centroidCount, int dimension) {
    int nearest = impl.tryClosestCentroid(point, pointOffset, centroids, centroidCount, dimension);
    // Hot path, and production runs with -ea: check only the selected distance (O(dimension), no provider
    // call), which also catches a non-finite point. Centroids are checked where they are built.
    assert nearest < 0 || Float.isFinite(squareDistanceForAssert(point, pointOffset, centroids, nearest * dimension, dimension));
    return nearest;
  }

  /**
   * Optionally writes {@code source * multiplier} into the destination at the given offset.
   * The source and destination regions must not overlap. Returns {@code false}
   * without modifying the destination when unsupported.
   */
  public static boolean tryScaleTo(VectorFloat<?> source, VectorFloat<?> destination,
                                   int destinationOffset, float multiplier) {
    return impl.tryScaleTo(source, destination, destinationOffset, multiplier);
  }

  /**
   * Optionally subtracts {@code point} from {@code oldSum} and adds it to {@code newSum}.
   * All three vectors must have equal lengths and disjoint storage. Returns
   * {@code false} without modifying the sums when unsupported.
   */
  public static boolean trySubtractAddInPlace(VectorFloat<?> oldSum, VectorFloat<?> newSum,
                                             VectorFloat<?> point) {
    return impl.trySubtractAddInPlace(oldSum, newSum, point);
  }

  /**
   * Optionally writes squared distances from the points to the centroid into scratch,
   * then updates the componentwise minima. Points must have the centroid's dimension;
   * input and output storage must be disjoint. Returns {@code false} without modifying
   * either output when unsupported, so callers can use their existing loops.
   */
  public static boolean tryUpdateKMeansDistances(VectorFloat<?>[] points, VectorFloat<?> centroid,
                                                  VectorFloat<?> minima, VectorFloat<?> scratch) {
    return impl.tryUpdateKMeansDistances(points, centroid, minima, scratch);
  }

  /**
   * Optionally writes the closest contiguous centroid of each of {@code count} points stored one dimension per row
   * (coordinate j of point i at {@code j * count + i}) into {@code nearest}, keeping the first centroid on equal
   * squared L2 distances. Returns {@code false} without writing when unsupported.
   */
  public static boolean tryClosestCentroids(VectorFloat<?> block, int count, int dimension,
                                            VectorFloat<?> centroids, int centroidCount, int[] nearest) {
    return impl.tryClosestCentroids(block, count, dimension, centroids, centroidCount, nearest);
  }

  /**
   * As {@link #tryClosestCentroids}, by the anisotropic loss of unit-length points (see
   * {@link VectorUtilSupport#tryClosestCentroidsAnisotropic}). Returns {@code false} without writing when unsupported.
   */
  public static boolean tryClosestCentroidsAnisotropic(VectorFloat<?> block, int count, int dimension,
                                                       VectorFloat<?> pointNormsSquared, VectorFloat<?> centroids,
                                                       VectorFloat<?> centroidNormsSquared, int centroidCount,
                                                       float parallelCostMultiplier, int[] nearest) {
    return impl.tryClosestCentroidsAnisotropic(block, count, dimension, pointNormsSquared, centroids, centroidNormsSquared,
                                               centroidCount, parallelCostMultiplier, nearest);
  }

  /**
   * Optionally lowers each point's k-means++ minimum to its squared L2 distance from one centroid, for points stored
   * as for {@link #tryClosestCentroids}, and returns the sum of the updated minima. Returns a negative value without
   * writing when unsupported.
   */
  public static float tryUpdateMinima(VectorFloat<?> block, int count, int dimension,
                                      VectorFloat<?> centroids, int centroidOffset, VectorFloat<?> minima, int minimaOffset) {
    return impl.tryUpdateMinima(block, count, dimension, centroids, centroidOffset, minima, minimaOffset);
  }

  private static float squareDistanceForAssert(VectorFloat<?> a, int aOffset, VectorFloat<?> b, int bOffset, int length) {
    float sum = 0;
    for (int i = 0; i < length; i++) {
      float d = a.get(aOffset + i) - b.get(bOffset + i);
      sum += d * d;
    }
    return sum;
  }

  /**
   * Modifies the argument to be unit length, dividing by its l2-norm. IllegalArgumentException is
   * thrown for zero vectors.
   *
   * @param v the vector to normalize
   */
  public static void l2normalize(VectorFloat<?> v) {
    double squareSum = dotProduct(v, v);
    if (squareSum == 0) {
      throw new IllegalArgumentException("Cannot normalize a zero-length vector");
    }
    double length = Math.sqrt(squareSum);
    scale(v, (float) (1.0 / length));
  }

  public static VectorFloat<?> sum(List<VectorFloat<?>> vectors) {
    if (vectors.isEmpty()) {
      throw new IllegalArgumentException("Input list cannot be empty");
    }

    return impl.sum(vectors);
  }

  public static float sum(VectorFloat<?> vector) {
    return impl.sum(vector);
  }

  public static void scale(VectorFloat<?> vector, float multiplier) {
    impl.scale(vector, multiplier);
  }

  public static void addInPlace(VectorFloat<?> v1, VectorFloat<?> v2) {
    impl.addInPlace(v1, v2);
  }

  public static void addInPlace(VectorFloat<?> v1, float value) {
    impl.addInPlace(v1, value);
  }

  public static void subInPlace(VectorFloat<?> v1, VectorFloat<?> v2) {
    impl.subInPlace(v1, v2);
  }

  /** @see VectorUtilSupport#dotProductMulti */
  public static void dotProductMulti(VectorFloat<?> vector, VectorFloat<?>[] queries, int count, float[] out) {
    impl.dotProductMulti(vector, queries, count, out);
  }


  public static void subInPlace(VectorFloat<?> vector, float value) {
    impl.subInPlace(vector, value);
  }

  public static VectorFloat<?> sub(VectorFloat<?> lhs, VectorFloat<?> rhs) {
    return impl.sub(lhs, rhs);
  }

  public static VectorFloat<?> sub(VectorFloat<?> lhs, float value) {
    return impl.sub(lhs, value);
  }

  public static VectorFloat<?> sub(VectorFloat<?> a, int aOffset, VectorFloat<?> b, int bOffset, int length) {
    return impl.sub(a, aOffset, b, bOffset, length);
  }

  public static void minInPlace(VectorFloat<?> distances1, VectorFloat<?> distances2) {
    impl.minInPlace(distances1, distances2);
  }

  public static float assembleAndSum(VectorFloat<?> data, int dataBase, ByteSequence<?> dataOffsets) {
    return impl.assembleAndSum(data, dataBase, dataOffsets);
  }

  public static float assembleAndSum(VectorFloat<?> data, int dataBase, ByteSequence<?> dataOffsets, int dataOffsetsOffset, int dataOffsetsLength) {
    return impl.assembleAndSum(data, dataBase, dataOffsets, dataOffsetsOffset, dataOffsetsLength);
  }

  /**
   * The calling thread's gather scratch for the overloads that take one: get it once per scorer that stays on this
   * thread. May be null when the provider needs none. A scorer that may move to another thread borrows its own
   * ({@link #gatherScratchLength}).
   */
  public static int[] gatherScratch() {
    return impl.gatherScratch();
  }

  /** The length of a gather scratch for the overloads that take one, or 0 when the provider needs none. */
  public static int gatherScratchLength() {
    return impl.gatherScratchLength();
  }

  /**
   * As {@link #assembleAndSum(VectorFloat, int, ByteSequence, int, int)}, gathering through {@code scratch} (from
   * {@link #gatherScratch}). Hot callers pass it in: a per-thread lookup inside the kernel deoptimizes it when a new
   * thread first calls it.
   */
  public static float assembleAndSum(VectorFloat<?> data, int dataBase, ByteSequence<?> dataOffsets, int dataOffsetsOffset, int dataOffsetsLength, int[] scratch) {
    return impl.assembleAndSum(data, dataBase, dataOffsets, dataOffsetsOffset, dataOffsetsLength, scratch);
  }

  public static int pqCodePairStride(int minWidth, int maxWidth) {
    return impl.pqCodePairStride(minWidth, maxWidth);
  }

  public static boolean pqCodePairUsesTable(int minWidth) {
    return impl.pqCodePairUsesTable(minWidth);
  }

  public static boolean pqDecodeSupported(int width) {
    return impl.pqDecodeSupported(width);
  }

  public static Object pqDecodeScratch(int floats) {
    return impl.pqDecodeScratch(floats);
  }

  public static float pqDecode(VectorFloat<?> codebooks, int clusterCount, int width, int subspaces,
                               ByteSequence<?> code, int codeOffset, Object scratch, int offset) {
    return impl.pqDecode(codebooks, clusterCount, width, subspaces, code, codeOffset, scratch, offset);
  }

  public static float pqDecodeAndCompare(VectorFloat<?> codebooks, int clusterCount, int width, int subspaces,
                                         ByteSequence<?> code, int codeOffset, Object scratch, int offset,
                                         int otherOffset, float[] result) {
    return impl.pqDecodeAndCompare(codebooks, clusterCount, width, subspaces, code, codeOffset, scratch, offset,
                                   otherOffset, result);
  }

  /** See {@link VectorUtilSupport#pqScratchDot}: {@code length} is a multiple of 64 floats. */
  public static float pqScratchDot(Object scratch, int offset1, int offset2, int length) {
    return impl.pqScratchDot(scratch, offset1, offset2, length);
  }

  /** See {@link VectorUtilSupport#pqScratchClear}. */
  public static void pqScratchClear(Object scratch, int offset, int length) {
    impl.pqScratchClear(scratch, offset, length);
  }

  /** See {@link VectorUtilSupport#pqScratchSquareDistance}: {@code length} is a multiple of 64 floats. */
  public static float pqScratchSquareDistance(Object scratch, int offset1, int offset2, int length) {
    return impl.pqScratchSquareDistance(scratch, offset1, offset2, length);
  }

  public static float pqCodePairSimilarity(boolean dot, VectorFloat<?> codebooks, int clusterCount,
                                          int[] subspaceOffsets, int[] subspaceWidths, int minWidth, int maxWidth, int[] dimBase,
                                          ByteSequence<?> code1, int offset1, ByteSequence<?> code2, int offset2) {
    return impl.pqCodePairSimilarity(dot, codebooks, clusterCount, subspaceOffsets, subspaceWidths, minWidth, maxWidth, dimBase,
                                     code1, offset1, code2, offset2);
  }

  public static float assembleAndSumPQ(VectorFloat<?> data, int subspaceCount, ByteSequence<?> dataOffsets1, int dataOffsetsOffset1, ByteSequence<?> dataOffsets2, int dataOffsetsOffset2, int clusterCount) {
    return impl.assembleAndSumPQ(data, subspaceCount, dataOffsets1, dataOffsetsOffset1, dataOffsets2, dataOffsetsOffset2, clusterCount);
  }

  /** See {@link VectorUtilSupport#int8DotProduct}. */
  public static int int8DotProduct(byte[] a, int aOffset, byte[] b, int bOffset, int length) {
    return impl.int8DotProduct(a, aOffset, b, bOffset, length);
  }

  /** See {@link VectorUtilSupport#int8DotProducts}. */
  public static void int8DotProducts(byte[] query, int queryOffset, byte[] rows, int stride, int count, int length, int[] out) {
    impl.int8DotProducts(query, queryOffset, rows, stride, count, length, out);
  }

  /** See {@link VectorUtilSupport#nearestAffineInt8}. */
  public static void nearestAffineInt8(byte[] vectors, int vectorStride, int[] queries, int queryCount, byte[] rows, int stride,
                                       int dimension, int first, int count, float[] bars, int[] hitCounts, int[] hitRows, float[] hitDistances) {
    impl.nearestAffineInt8(vectors, vectorStride, queries, queryCount, rows, stride, dimension, first, count, bars, hitCounts, hitRows, hitDistances);
  }

  /** See {@link VectorUtilSupport#affineInt8Distances}. */
  public static void affineInt8Distances(byte[] query, int queryOffset, byte[][] arrays, long[] where, int count, int dimension,
                                         long[] next, int nextCount, float[] distances) {
    impl.affineInt8Distances(query, queryOffset, arrays, where, count, dimension, next, nextCount, distances);
  }

  /**
   * Returns the dot product of two signed int8 byte vectors.
   *
   * @throws IllegalArgumentException if the vectors' dimensions differ.
   */
  public static float dotProduct(ByteSequence<?> a, ByteSequence<?> b) {
    if (a.length() != b.length()) {
      throw new IllegalArgumentException("vector dimensions differ: " + a.length() + "!=" + b.length());
    }
    return impl.dotProduct(a, b);
  }

  /**
   * Returns the sum of squared differences of two signed int8 byte vectors.
   *
   * @throws IllegalArgumentException if the vectors' dimensions differ.
   */
  public static float squareL2Distance(ByteSequence<?> a, ByteSequence<?> b) {
    if (a.length() != b.length()) {
      throw new IllegalArgumentException("vector dimensions differ: " + a.length() + "!=" + b.length());
    }
    return impl.squareDistance(a, b);
  }

  /**
   * Returns the cosine similarity of two signed int8 byte vectors.
   * <p>
   * As with the float overload, zero vectors (all components zero) are not supported: their norm is zero,
   * so the result is NaN. Callers must not pass zero vectors; this is checked with an assertion.
   *
   * @throws IllegalArgumentException if the vectors' dimensions differ.
   */
  public static float cosine(ByteSequence<?> a, ByteSequence<?> b) {
    if (a.length() != b.length()) {
      throw new IllegalArgumentException("vector dimensions differ: " + a.length() + "!=" + b.length());
    }
    float r = impl.cosine(a, b);
    assert Float.isFinite(r) : String.format("cosine(%s, %s) = %s", a, b, r);
    return r;
  }

  public static int hammingDistance(long[] v1, long[] v2) {
    return impl.hammingDistance(v1, v2);
  }

  public static void calculatePartialSums(VectorFloat<?> codebook, int codebookIndex, int size, int clusterCount, VectorFloat<?> query, int offset, VectorSimilarityFunction vsf, VectorFloat<?> partialSums) {
    impl.calculatePartialSums(codebook, codebookIndex, size, clusterCount, query, offset, vsf, partialSums);
  }

  public static void calculatePartialSumsTransposed(VectorFloat<?> transposed, int[] subspaceSizes, int[] subspaceOffsets,
                                                    int clusterCount, VectorFloat<?> query, VectorFloat<?> center,
                                                    VectorSimilarityFunction vsf, VectorFloat<?> partialSums) {
    impl.calculatePartialSumsTransposed(transposed, subspaceSizes, subspaceOffsets, clusterCount, query, center, vsf,
                                        partialSums);
  }

  /**
   * PQ-encodes one point from transposed codebooks: see {@link VectorUtilSupport#closestCentroidsTransposed}. Callers
   * must supply finite centroids; with assertions enabled, the chosen distances are checked, which also catches a
   * non-finite point (a free check on the returned sum). Returns the sum of the chosen squared distances.
   */
  public static float closestCentroidsTransposed(VectorFloat<?> transposed, int[] subspaceSizes, int[] subspaceOffsets,
                                                int clusterCount, VectorFloat<?> point, VectorFloat<?> center,
                                                ByteSequence<?> codes) {
    float distance = impl.closestCentroidsTransposed(transposed, subspaceSizes, subspaceOffsets, clusterCount, point,
                                                     center, codes);
    assert Float.isFinite(distance);
    return distance;
  }

  public static void calculatePartialSelfMagnitudes(VectorFloat<?> codebook, int codebookIndex, int size, int clusterCount, VectorFloat<?> partialMagnitudes) {
    impl.calculatePartialSelfMagnitudes(codebook, codebookIndex, size, clusterCount, partialMagnitudes);
  }

  /**
   * Calculates the maximum value in the vector.
   * @param v vector
   * @return the maximum value, or -Float.MAX_VALUE if the vector is empty
   */
  public static float max(VectorFloat<?> v) {
    return impl.max(v);
  }

  /**
   * Calculates the minimum value in the vector.
   * @param v vector
   * @return the minimum value, or Float.MAX_VALUE if the vector is empty
   */
  public static float min(VectorFloat<?> v) {
    return impl.min(v);
  }

  public static float pqDecodedCosineSimilarity(ByteSequence<?> encoded, int clusterCount, VectorFloat<?> partialSums, VectorFloat<?> aMagnitude, float bMagnitude) {
    return impl.pqDecodedCosineSimilarity(encoded, clusterCount, partialSums, aMagnitude, bMagnitude);
  }

  public static float pqDecodedCosineSimilarity(ByteSequence<?> encoded, int encodedOffset, int encodedLength, int clusterCount, VectorFloat<?> partialSums, VectorFloat<?> aMagnitude, float bMagnitude) {
    return impl.pqDecodedCosineSimilarity(encoded, encodedOffset, encodedLength, clusterCount, partialSums, aMagnitude, bMagnitude);
  }

  /** As the overload without {@code scratch}, gathering through it (see {@link #gatherScratch}). */
  public static float pqDecodedCosineSimilarity(ByteSequence<?> encoded, int encodedOffset, int encodedLength, int clusterCount, VectorFloat<?> partialSums, VectorFloat<?> aMagnitude, float bMagnitude, int[] scratch) {
    return impl.pqDecodedCosineSimilarity(encoded, encodedOffset, encodedLength, clusterCount, partialSums, aMagnitude, bMagnitude, scratch);
  }

  /**
   * Like {@link #min(VectorFloat)}, with a provider-specific implementation for NVQ setup.
   * Does not modify the input; returns {@link Float#MAX_VALUE} for an empty vector.
   */
  public static float nvqMin(VectorFloat<?> vector) { return impl.nvqMin(vector); }

  /** Like {@link #scale(VectorFloat, float)}, multiplying the NVQ setup vector in place. */
  public static void nvqScale(VectorFloat<?> vector, float multiplier) { impl.nvqScale(vector, multiplier); }

  /**
   * Returns a new vector containing {@code a - b} for NVQ setup. Inputs must have
   * equal dimensions; neither input is modified.
   */
  public static VectorFloat<?> nvqSub(VectorFloat<?> a, VectorFloat<?> b) { return impl.nvqSub(a, b); }

  /**
   * Returns a new vector containing the difference of the specified NVQ setup regions.
   * Offsets and length are in float elements; both regions must be in bounds.
   * Neither input is modified, including when their storage overlaps.
   */
  public static VectorFloat<?> nvqSub(VectorFloat<?> a, int aOffset, VectorFloat<?> b, int bOffset, int length) {
    return impl.nvqSub(a, aOffset, b, bOffset, length);
  }

  public static float nvqDotProduct8bit(VectorFloat<?> vector, ByteSequence<?> bytes, float growthRate, float midpoint, float minValue, float maxValue) {
    return impl.nvqDotProduct8bit(vector, bytes, growthRate, midpoint, minValue, maxValue);
  }

  public static float nvqSquareL2Distance8bit(VectorFloat<?> vector, ByteSequence<?> bytes, float growthRate, float midpoint, float minValue, float maxValue) {
    return impl.nvqSquareL2Distance8bit(vector, bytes, growthRate, midpoint, minValue, maxValue);
  }

  /** Whether NVQ scoring should use the packed cosine result instead of the array result. */
  public static boolean supportsNvqCosine8bitPacked() {
    return impl.supportsNvqCosine8bitPacked();
  }

  /**
   * Like {@link #nvqCosine8bit}, returning two floats as raw bits in a long:
   * low 32 bits contain the dot sum; high 32 bits contain the reconstructed squared magnitude.
   * The vector, centroid and quantized bytes follow the same layout as the array-returning method.
   */
  public static long nvqCosine8bitPacked(VectorFloat<?> vector, ByteSequence<?> bytes, float growthRate,
                                        float midpoint, float minValue, float maxValue, VectorFloat<?> centroid) {
    return impl.nvqCosine8bitPacked(vector, bytes, growthRate, midpoint, minValue, maxValue, centroid);
  }

  public static float[] nvqCosine8bit(VectorFloat<?> vector, ByteSequence<?> bytes, float growthRate, float midpoint, float minValue, float maxValue, VectorFloat<?> centroid) {
    return impl.nvqCosine8bit(vector, bytes, growthRate, midpoint, minValue, maxValue, centroid);
  }

  public static void nvqShuffleQueryInPlace8bit(VectorFloat<?> vector) {
    impl.nvqShuffleQueryInPlace8bit(vector);
  }

  public static void nvqQuantize8bit(VectorFloat<?> vector, float growthRate, float midpoint, float minValue, float maxValue, ByteSequence<?> destination) {
    impl.nvqQuantize8bit(vector, growthRate, midpoint, minValue, maxValue, destination);
  }

  public static float nvqLoss(VectorFloat<?> vector, float growthRate, float midpoint, float minValue, float maxValue, int nBits) {
    return impl.nvqLoss(vector, growthRate, midpoint, minValue, maxValue, nBits);
  }

  /**
   * Optionally performs NVQ's coarse/fine growth-rate search without modifying the vector.
   * Returns {@link Float#NaN} when unsupported, so callers can use their Java search.
   */
  public static float tryNvqGrowthRate(VectorFloat<?> vector, float minValue, float maxValue, int nBits) {
    return impl.tryNvqGrowthRate(vector, minValue, maxValue, nBits);
  }

  public static float nvqUniformLoss(VectorFloat<?> vector, float minValue, float maxValue, int nBits) {
    return impl.nvqUniformLoss(vector, minValue, maxValue, nBits);
  }
}
