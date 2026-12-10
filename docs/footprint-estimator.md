# Footprint estimator

`FootprintEstimator` estimates the disk space and memory of the indexes a BenchYAML config builds, for a
dataset of a given dimension and size. It needs neither the dataset nor a build: give it a config, a
dimension and a vector count, and it prints one estimate per index the config would build and search.

It answers three questions for every configuration in a sweep:

- **Disk:** how large are the graph file and any compressed vectors stored beside it?
- **Build memory:** how much memory does building need at its peak?
- **Search memory:** how much heap does searching need, and how much page cache keeps the index resident?

## Running it

Build the examples jar once from the repository root, with JDK 22 or newer:

```bash
mvn -pl jvector-examples -am -DskipTests package
JAR=$(ls jvector-examples/target/jvector-examples-*-jar-with-dependencies.jar)
```

If `ls` finds more than one jar (an older version left in `target/`), set `JAR` to the current one, or the
class will not be found.

Then run it from the repository root:

```bash
java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED \
  -cp "$JAR" io.github.jbellis.jvector.example.FootprintEstimator \
  <config> <dimension> <vectorCount> [COSINE|DOT_PRODUCT|EUCLIDEAN]
```

| Argument | Meaning |
|---|---|
| `config` | A BenchYAML index-parameters file: a path, or a name under `jvector-examples/yaml-configs/index-parameters/` |
| `dimension` | Vector dimension |
| `vectorCount` | Number of base vectors |
| similarity | Optional; defaults to `COSINE`. It affects ASH models and PQ centering. |

The config's `dataset` entry is ignored; the dimension and count stand in for it. A run takes from a few
seconds to about a minute, mostly spent training small models (see [How it works](#how-it-works)).

### On Linux

The command is the same. Linux is also the only platform where ASH training can use a native BLAS/LAPACK
library, which changes the training estimate (see [Native training memory](#native-training-memory)). To
estimate with a native library, install one first; netlib loads the system's `libblas.so.3` and
`liblapack.so.3`:

```bash
# Debian/Ubuntu
sudo apt-get install -y libopenblas0 liblapack3
# RHEL/Rocky/Fedora
sudo dnf install -y openblas lapack

cd jvector
mvn -pl jvector-examples -am -DskipTests package
JAR=$(ls jvector-examples/target/jvector-examples-*-jar-with-dependencies.jar)
java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED \
  -cp "$JAR" io.github.jbellis.jvector.example.FootprintEstimator cap-1M.yml 1024 1000000 DOT_PRODUCT
```

The first lines of the output say which implementation was loaded, for example
`BLAS/LAPACK for ASH training: JNIBLAS/JNILAPACK (native library, its memory measured)`. If it names
`VectorBLAS`, `Java11BLAS` or `F2jLAPACK`, netlib found no native library and runs pure Java.

## Reading the output

One entry is printed per unique combination of construction parameters, feature set and search
compression. Sweeps are never averaged: a config with two degrees, fused and unfused graphs, and PQ and ASH
search produces a separate entry for each combination. For example:

```
M=32, efConstruction=100, neighborOverflow=1.2, addHierarchy=true, ..., reranking=NVQ
  build compression  AsymmetricHashing[origDim=1024, encodedBits=1024, ..., bitsPerDimension=2, ...]
  search compression AsymmetricHashing[origDim=1024, encodedBits=1024, ..., bitsPerDimension=2, ...]
  features           [NVQ_VECTORS, FUSED_ASH]
  graph file 4.96 GiB: header 1.93 MiB, base layer 4.95 GiB (5,316-byte records, unaligned), upper layers 4.18 MiB, ...
  disk total 4.96 GiB (5,328,559,852 bytes)
  RAM, build peak 4.36 GiB, the larger of
    training 4.09 GiB: source vectors 3.85 GiB, model training 248.76 MiB heap + 0 B native
    construction 4.36 GiB: source vectors 3.85 GiB, build codes 141.28 MiB, graph 383.57 MiB, ..., scratch 579.74 KiB (41.41 KiB x 14 threads)
  RAM, search heap 23.34 MiB: index 22.99 MiB, search codes 0 B, scratch 365.89 KiB (26.13 KiB x 14 threads); page cache to hold the index 4.96 GiB
```

| Line | Contents |
|---|---|
| parameters | The construction point, as BenchYAML reports it |
| build / search compression | The models the graph is built and searched with, with their parameters; `none` for full precision |
| features | The features written to the graph file |
| graph file | The file's size and its parts: header, base-layer records (with page-alignment padding), upper layers, fused layer-1 codes, separated features, footer |
| compressed vectors | Only when search uses PQ, ASH or BQ codes that are not fused into the graph: the codes and model stored beside it |
| disk total | Graph file plus compressed vectors |
| build peak | The larger of the two build phases below |
| training | Source vectors plus the heap and native memory of training the largest model |
| construction | Source vectors, the codes the graph is built with, the graph under construction, models the writer adds, and per-thread scratch |
| search heap | The open index (models in its header, cached upper layers, fused upper-layer codes), unfused search codes, and per-thread scratch |
| page cache | Graph file plus compressed vectors: what keeps the whole index resident |

Combinations BenchYAML would refuse are listed as `not built`, with the reason: fused PQ needs PQ
construction with 256 clusters, and fused ASH needs ASH construction. In-memory index types report no graph
file; their search heap is the graph and vectors.

### Assumptions

These come from how BenchYAML runs, and are stated in the output where they apply:

- **Source vectors** are held on the heap during the build, unless the config sets
  `useDatasetPrefetching: true`.
- **Construction threads** are `construction.workers`, or the number of physical cores.
- **Search threads** are the largest of `search.workers`, or the number of physical cores. The defaults
  depend on the machine running the estimator; each scratch figure is printed per thread so it can be
  recomputed for another machine.
- **Format version** is the current on-disk version.

## Accuracy

| Estimate | Checked against | Result |
|---|---|---|
| Graph file | Files written by the real writer, four layouts | Exact, given the graph's layer sizes |
| Upper layers | A built graph | Expected sizes; random spread is a small share of the file |
| Compressed vectors on disk | Files written by `CompressedVectors.write` | Exact (fixed model plus a code per vector) |
| On-heap graph | Retained heap of a 40,000-node graph | Within about 1% |
| Open on-disk index | Retained heap of a loaded index | Within about 4% |
| Model training, heap | Training measured directly at 8,192 vectors | Within about 4% (ASH), 1% (PQ) |
| Native training memory | Pure-Java BLAS, no native provider (no native memory) | High by 20-70 MB, depending on the machine |

The estimates cover jvector's own data. They do not include the JVM's own overhead (class metadata,
compiled code, GC structures), so a process's resident memory is somewhat larger. Searcher scratch is
measured on a 20,000-node graph and is slightly low for much larger graphs. Fused search scratch is
approximated by the same model's scoring of unfused codes. Caches that queries build lazily, such as a PQ
cosine table, are not included.

## How it works

Nothing is hand-copied from the format or the library: sizes come from the library's own classes and
memory accounting, applied to small real objects and scaled to the requested size.

### Disk

`DiskFootprint` (in `jvector-examples`, package `io.github.jbellis.jvector.graph.disk`, to share the
writer's package-private layout classes) follows the writer's layout: a header, one base-layer record per
node (padded when page-aligned), one record per node of each upper layer, the fused source codes of layer 1,
separated features, and a footer that repeats the header. Feature sizes come from real `Feature` objects
whose models are trained on 2,048 random vectors of the requested dimension; a model's size depends on its
shape, not its data. Upper layers take their expected sizes: a node reaches level `l` with probability
`M^-l`. Unfused compressed vectors are written for two sample sizes and extrapolated, since the format is a
fixed model plus one code per vector.

### Memory

- **Graph and index:** `RamFootprint` uses the library's per-node accounting
  (`OnHeapGraphIndex.ramBytesUsedOneNode`, `OnDiskGraphIndex.ramBytesUsed`) and adds the map containers it
  leaves out.
- **Codes and models:** `ramBytesUsed()` of real encoded samples at two sizes, extrapolated.
- **Per-thread scratch:** `ScratchProbe` keeps 64 real searchers alive after searches on a small graph with
  the config's degree and widths, and measures their retained heap. For scoring state, it starts 16 threads
  that each prepare one query or insertion with the real model and stay parked, so their thread-local tables
  stay alive, then measures the retained heap. Retained heap, not allocation, is measured: before the JIT
  compiles the scorer, interpreted Vector API code allocates megabytes of short-lived objects per call.
- **Model training heap:** `TrainingProbe` trains repeatedly for at least 1.5 seconds while a monitor thread
  forces a full collection every 25 ms and records the largest live heap. Training reads a capped sample
  (PQ up to 128,000 vectors, ASH up to 20 × dimension or its training window), measured directly up to
  4,096 vectors and otherwise extrapolated from 2,048 and 4,096. Both points are powers of two because ASH's
  memory rises in steps there, where LAPACK asks for a larger SVD workspace; the line through them bounds the
  steps from above.

### Native training memory

ASH trains with BLAS and LAPACK through netlib, which uses a native library when the system has one (Linux
only: netlib ships its native shim only for Linux) and pure Java otherwise. With JVector's native provider
(Linux, Java 22 and newer), ASH models also prepare native projections, whatever netlib runs. Without either,
training uses no native memory, and the estimator reports 0 without measuring. PQ, NVQ and BQ always train in
Java. On systems other than Linux and macOS the estimator cannot read peak memory and reports 0.

With a native library, `NativeTrainingProbe` trains once in a child JVM whose heap is fixed and touched up
front (`-Xms` equal to `-Xmx`, `-XX:+AlwaysPreTouch`), so heap growth cannot change the process's memory. It
reads the process's peak memory as the kernel tracks it (`VmHWM` on Linux, `phys_footprint_peak` on macOS)
and subtracts the growth of the JVM's own native memory as Native Memory Tracking reports it, except NMT's
"Other" category, where memory allocated through FFM and Unsafe appears. What remains is the library and its
buffers, plus transient JVM arenas NMT cannot attribute to the run, so the figure is high by 20-70 MB,
depending on the machine.

The native measurement has been checked only with pure-Java BLAS and no native provider, where it reports
that floor: 10-33 MB on small Linux and macOS machines, varying from run to run, and 60-68 MB on a 64-CPU
AVX-512 Linux runner. Running the estimator on Linux with
OpenBLAS installed, or with the native provider, is the check that it measures a native library's buffers.

## Tests

The estimates are checked by five test classes in `jvector-examples`:

```bash
mvn -pl jvector-examples -am test \
  -Dtest='DiskFootprintTest,RamFootprintTest,ScratchProbeTest,TrainingProbeTest,NativeTrainingProbeTest' \
  -Dsurefire.failIfNoSpecifiedTests=false
```

The floor check in `NativeTrainingProbeTest` depends on the machine, so it runs only when asked for: add
`-Djvector.test.nativeTrainingFloor=true`.

| Test | Checks |
|---|---|
| `DiskFootprintTest` | Graph file sizes against written files, for inline vectors, page alignment, fused PQ and fused ASH; expected layer sizes against a built graph |
| `RamFootprintTest` | On-heap graph and on-disk index estimates against measured retained heap |
| `ScratchProbeTest` | PQ scratch includes its lookup table; build scratch is what threads retain; searcher scratch grows with width |
| `TrainingProbeTest` | Training heap extrapolation against direct measurement, for PQ and ASH |
| `NativeTrainingProbeTest` | No native memory for PQ or pure-Java ASH; the measurement floor with pure-Java BLAS (opt-in) |

## Source files

All in `jvector-examples/src/main/java/io/github/jbellis/jvector/`:

| File | Role |
|---|---|
| `example/FootprintEstimator.java` | Command line, sweep expansion, output |
| `graph/disk/DiskFootprint.java` | Graph file layout and size |
| `example/RamFootprint.java` | Memory estimate and its parts |
| `example/ScratchProbe.java` | Per-thread scratch measurement |
| `example/TrainingProbe.java` | Model training heap measurement |
| `example/NativeTrainingProbe.java` | Native training memory measurement (child JVM) |
| `example/util/CompressorParameters.java` | Training sample sizes (`trainingVectorCount`) and sample training (`forSample`) |
