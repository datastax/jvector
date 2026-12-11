# Legacy on-disk format fixtures

Indexes and compressed vectors written by **jvector 4.0.0-rc.8-hf1**, the release Cassandra ships, at on-disk
format versions 4, 5 and 6. `TestLegacyFormatFixtures` reads, searches, rewrites and compacts them with the current
release, and checks that the old release reads the same layouts written by the current one.
`TestOlderFormatVersions` covers versions 4 to `OnDiskGraphIndex.CURRENT_VERSION` with indexes the current release
writes itself, and `TestCassandraUsagePatterns` replays the way Cassandra writes and reads its indexes.

`manifest.txt` lists the fixtures; the tests read it, so a fixture added there is tested without code changes.

| Fixture | Version | Similarity | Features | Notes |
| --- | --- | --- | --- | --- |
| `v4-inline-cosine` | 4 | COSINE | inline vectors | Cassandra, SAI ec: hierarchy, index at offset 16, PQ sidecar |
| `v4-nvq-cosine` | 4 | COSINE | NVQ | Cassandra, SAI ec with NVQ enabled: no full-precision vectors, PQ sidecar |
| `v4-gaps-euclidean` | 4 | EUCLIDEAN | inline vectors | renumbered with every second ordinal a gap, at offset 16 |
| `v4-separated-nvq-dot` | 4 | DOT_PRODUCT | NVQ, separated vectors | hierarchy, anisotropic PQ sidecar |
| `v4-inline-separatednvq-cosine` | 4 | COSINE | inline vectors, separated NVQ | parallel writer, BQ sidecar |
| `v5-inline-euclidean` | 5 | EUCLIDEAN | inline vectors | first footer format, sequential writer, PQ sidecar |
| `v6-fusedpq-dot` | 6 | DOT_PRODUCT | inline vectors, fused PQ | first format with fused PQ |
| `v6-inline-fusedpq-cosine` | 6 | COSINE | inline vectors, fused PQ | Cassandra, SAI fa and later: parallel writer at offset 16, PQ codebook beside it |
| `v6-nvq-fusedpq-euclidean` | 6 | EUCLIDEAN | NVQ, fused PQ | Cassandra, SAI fa and later with NVQ enabled |

Each fixture `<name>` has:

- `<name>.graph`: the index, after 16 bytes of filler when it is at an offset;
- `<name>.vectors`: its vectors by ordinal (count and dimension, then per ordinal a presence byte and the floats);
- `<name>.adjacency`: its graph as 4.0.0-rc.8-hf1 read it back (levels, entry node, nodes and neighbor lists);
- `<name>.pq` or `<name>.bq`: its compressed vectors, after 8 bytes of filler, when it has a sidecar;
  `<name>.pqcodebook`: the PQ codebook alone, as Cassandra keeps it beside an index with fused PQ.

## The programs

`GenerateLegacyFixtures.java` and `ReadLegacyFixtures.java` are not compiled by the build. They use only API that
4.0.0-rc.8-hf1 shares with the current release, so each runs against either:

- `GenerateLegacyFixtures` with the old release writes these fixtures; with the current release it writes the same
  layouts, for the old release to read.
- `ReadLegacyFixtures` reads every fixture in a directory as Cassandra reads its indexes (from the header, and from the
  footer) and checks it against its own `.vectors` and `.adjacency`, its sidecars, and search recall. It exits 1 on
  any failure.

`TestLegacyFormatFixtures.testOldReleaseReadsThisReleasesFiles` runs both, each in its own JVM: the current release
writes, the old release reads. The build does not depend on the old release, so the test runs only when given its jar,
and is reported as skipped otherwise. Run it before a release that a Cassandra node may roll back from, or that may
share a cluster with nodes still on the old release:

```bash
mvn -pl jvector-tests -am test -Dtest=TestLegacyFormatFixtures -Dsurefire.failIfNoSpecifiedTests=false \
    -Djvector.test.legacyJar=$HOME/.m2/repository/io/github/jbellis/jvector/4.0.0-rc.8-hf1/jvector-4.0.0-rc.8-hf1.jar
```

(`mvn dependency:get -Dartifact=io.github.jbellis:jvector:4.0.0-rc.8-hf1` fetches the jar if it is not there.)

## Regenerating

From this directory, with the released jar and its dependencies:

```bash
M=~/.m2/repository
DEPS=$M/org/agrona/agrona/1.20.0/agrona-1.20.0.jar
DEPS=$DEPS:$M/org/apache/commons/commons-math3/3.6.1/commons-math3-3.6.1.jar
DEPS=$DEPS:$M/org/slf4j/slf4j-api/2.0.16/slf4j-api-2.0.16.jar
HF1=$M/io/github/jbellis/jvector/4.0.0-rc.8-hf1/jvector-4.0.0-rc.8-hf1.jar
java -cp $HF1:$DEPS GenerateLegacyFixtures.java .
# check them with the old release itself
java -cp $HF1:$DEPS ReadLegacyFixtures.java .
```

The vectors are seeded, but the graphs are built concurrently, so a new run writes different graphs; the tests
compare each index with its own `.vectors` and `.adjacency`, so regenerate all of a fixture's files together.

To cover another release (one with a newer format, once Cassandra ships it), add fixtures written by that release to
the manifest, and point the old-release check at its jar.
