# Performance

Benchmark reference for `anomstream`. Numbers come from Criterion
(`cargo bench`, wall-clock mean, `mimalloc` pinned); detection-quality
numbers come from the NAB / TSB-AD-M test corpora.

## Summary

On the [reference hardware](#reference-hardware), forest of 100 trees,
256 points per tree, 16 features:

| What                                 | Figure                                                  |
| ------------------------------------ | ------------------------------------------------------- |
| Score one point                      | **22 µs**                                               |
| Learn one point                      | **26 µs**                                               |
| Score and explain in one walk        | **34 µs**, ~40 % less than the two calls apart          |
| NAB `realKnownCause`, `score`        | ROC-AUC **0.823** (AWS Java 0.757, rrcf 0.748)          |
| TSB-AD-M, `score_codisp`             | ROC-AUC **0.768** on 192 of 200 series (AWS Java 0.753) |

Read these as orders of magnitude for this machine; the
[caveats](#caveats) say how far they move.

## Contents

1. [Methodology](#methodology) - harnesses, hardware, caveats
2. [Forest hot path](#forest-hot-path) - single-probe, batch, early-term, delete
3. [Forest design decisions](#forest-design-decisions) - explored / shipped optimisations
4. [Forest variants](#forest-variants) - dynamic-dim, drift-aware, shingled, thresholded
5. [Explainability](#explainability) - attribution, confidence, SAGE, persistence
6. [Companion primitives](#companion-primitives) - sketches, quantiles, per-feature, drift
7. [SOC / triage layer](#soc--triage-layer) - clustering, calibration, tenant pool
8. [Hot-path ingress](#hot-path-ingress) - sampler, rate cap, channel
9. [Matrix profile](#matrix-profile)
10. [Detection quality](#detection-quality) - NAB, TSB-AD-M, external baselines

---

## Methodology

Five Criterion harnesses across the workspace:

| Harness                             | Covers                                                                                                                                              |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `core/benches/forest_throughput.rs` | insert, score, attribution, codisp (batched + loop)                                                                                                 |
| `core/benches/extended.rs`          | bulk, early-term, forensic, tenant, stateless codisp, thresholded, delete                                                                           |
| `core/benches/modules.rs`           | 23 groups: shingled, matrix profile, t-digest/histogram, drift, ADWIN, SPOT/DSPOT, Fisher, dynamic-dim, companion primitives, explain/triage extras |
| `triage/benches/modules.rs`         | LSH clustering, Platt calibration, SAGE, cosine clusterer, feedback store                                                                           |
| `hotpath/benches/modules.rs`        | sampler, prefix rate cap, bounded MPSC channel                                                                                                      |

```bash
cargo bench -p anomstream-core                                      # core harnesses
cargo bench -p anomstream-triage --features std                     # triage harness
cargo bench -p anomstream-triage --features std,audit-integrity,postcard -- audit_chain
cargo bench -p anomstream-hotpath                                   # hotpath harness
cargo bench -p anomstream-core --bench modules                      # single harness
cargo bench -p anomstream-core -- --sample-size 10 --measurement-time 2  # quick
cargo bench -p anomstream-core --bench modules -- per_feature_ewma/ # single group
```

`cargo bench --workspace` builds every crate with its default features,
which leaves the triage harness out (it needs `std`) and the audit-chain
group out (it needs `audit-integrity` and `postcard`); run those two
explicitly.

Criterion HTML reports land in `target/criterion/`.

The workspace sets `[profile.bench]` to `lto = "fat"` and
`codegen-units = 1`, which is what both consumer workspaces (OSS agent
and Enterprise) build their release binaries with. A library's own
release profile never reaches its dependents, so measuring without it
would time cross-crate call boundaries the shipped binary does not have.

### Reference hardware

|           |                                                    |
| --------- | -------------------------------------------------- |
| CPU       | Intel Core i7-1370P (13th gen), 14C/20T, L3 24 MiB |
| Memory    | 32 GB DDR5                                         |
| Kernel    | Linux 7.0                                          |
| Allocator | mimalloc 0.1 (pinned in bench harness)             |
| Compiler  | rustc 1.99 stable                                  |

### Caveats

- **Cross-group variance** - `b.iter()` mutates a persistent forest and
  Criterion picks batch sizes per-op, so reservoir state drifts across
  groups. Trust ratios _within_ a group.
- **Cross-session variance** - numbers here were taken on an idle
  machine, `performance` power profile and energy-performance preference,
  `intel_pstate` active, every other workload stopped. Ratios are stable;
  absolutes move with thermal state.
- **Hybrid CPU** - six P-cores (CPUs 0-11) and eight E-cores (CPUs
  12-19); the scheduler puts the bench thread and rayon's workers on
  either, so parallel single-probe walks swing up to ~40 % run to run
  (10-15 % even under `taskset -c 0-11`). The figures on this page
  give the order of magnitude; to judge a change, measure the before
  and the after in the same session.
- **Parallel ceiling** - `score_many` reaches 5-8× on 14 cores and stops
  there, memory-bandwidth-bound once the working set spills L3.
- **Fan-out threshold** - single-probe ops below `num_trees × D = 1024`
  run the ensemble serially even with the `parallel` feature on, and the
  stateless codisp walk stays serial below 200 trees; see
  [Ensemble fan-out threshold](#ensemble-fan-out-threshold).

---

## Forest hot path

`(trees=100, sample=256, D=16)` unless noted.

The `forest_score` timings in this section, and the rows that include
a score (fused score and attribution, `update + score`, early
termination, thresholded), were taken before `score()` moved to the
expected inverse depth and have not been taken again on the reference
machine, so they are not current figures.

### Single-probe ops

`--sample-size 50 --warm-up-time 3 --measurement-time 8`:

| Workload                              | Time      | Throughput |
| ------------------------------------- | --------- | ---------- |
| `forest_update`                       | **26 µs** | ~39 k/s    |
| `forest_score`                        | **22 µs** | ~45 k/s    |
| `forest_attribution`                  | **32 µs** | ~32 k/s    |
| `forest_score_and_attribution`        | **34 µs** | ~29 k/s    |
| `forest_split_score_then_attribution` | **57 µs** | ~17 k/s    |

- Fused `score_and_attribution` is **~40 % faster** than `score` +
  `attribution` separately (one traversal, `34/57 ≈ 0.60`).
- Fused bbox SIMD kernel (`total_probability_of_cut`) saves one
  `min`/`max` pass per internal node.
- Node arenas are typed and split: a leaf is 12 B, an internal node a
  32 B record (cut, children, parent, mass) plus a `16 × D` B bounding
  box held in a parallel array, so a descent that follows the cuts
  reads two records per cache line and no box.
- `score`, `attribution` and the fused walk skip every ancestor whose
  box already holds the probe (its cut probability is exactly zero):
  the descent tests containment while the box holds the probe and runs
  the box kernel only from the first box that does not. The results are
  bit for bit those of the full walk.
- Measured against the previous layout on an 8-core Broadwell build
  host, `forest_throughput`, both binaries alternated three times,
  medians: `forest_update` 6 to 19 % faster up to 16 dimensions and
  level at 64; `forest_attribution` 2 to 10 % faster; `forest_score`
  within 5 % either way from 100 trees up, 10 % faster at 4 dimensions
  and 11 % slower at 50 trees of 128 points. The bench probes with
  uniform random points, which almost never fall inside a box below
  the root, so it measures the walk where it skips nothing: the box
  read from a second array is then a cost with no saving. The other
  figures in this document predate the split layout.

Across shapes:

| Config           | `trees × D` | `forest_update` | `forest_score` | `forest_attribution` |
| ---------------- | ----------- | --------------- | -------------- | -------------------- |
| `(50, 128, 16)`  | 800         | 6.4 µs          | 11.9 µs        | 30.3 µs              |
| `(100, 256, 4)`  | 400         | 10.4 µs         | 20.8 µs        | 26.2 µs              |
| `(100, 256, 14)` | 1400        | 35.8 µs         | 21.8 µs        | 30.3 µs              |
| `(100, 256, 16)` | 1600        | 25.6 µs         | 22.2 µs        | 31.5 µs              |
| `(150, 256, 14)` | 2100        | 28.6 µs         | 28.3 µs        | 39.4 µs              |
| `(200, 256, 16)` | 3200        | 33.0 µs         | 32.3 µs        | 47.4 µs              |
| `(100, 256, 64)` | 6400        | 71.6 µs         | 29.9 µs        | 65.5 µs              |
| `(200, 512, 16)` | 3200        | 39.5 µs         | 35.2 µs        | -                    |

Each row is a separate persistent forest that the previous group has
already mutated, so a row-to-row comparison carries the cross-group
variance above: the `(100, 256, 14)` update reads slower than the
`(100, 256, 16)` one for that reason, not for any structural one.

### Ensemble fan-out threshold

Per-tree work (~`D × depth`, a few hundred ns) is near rayon's dispatch
floor, so a _single_ ensemble walk fans out only when
`num_trees × D >= 1024` (`PARALLEL_FANOUT_MIN_WORK`). Every single-probe
read walk (score, attribution, fused and aggregate) and delete read that
constant. The insert walk of an update reads its own,
`UPDATE_FANOUT_MIN_WORK`, which is defined as equal to it for the reason
below.

**One threshold, not one per walk.** Each op alone crosses over at a
different point (update ~3200, score ~1400, attribution ~400), but a
stream interleaves an update and a read on every point, and two walks on
different arms pay to wake parked workers each time: the mixed stream
never beats the faster pure arm. `forest_stream`
(update then read on each iteration, µs, both walks serial / both walks
parallel / update serial and read parallel):

| `trees × D`           | update + score            | update + attribution      | update + codisp           |
| --------------------- | ------------------------- | ------------------------- | ------------------------- |
| 400 `(100, 256, 4)`   | **32.5** / 40.9 / 65.2    | **35.1** / 65.2 / 66.7    | **24.5** / 61.0 / 59.7    |
| 800 `(50, 128, 16)`   | **18.3** / 38.4 / 42.2    | **33.6** / 61.0 / 51.7    | **13.1** / 36.1 / 42.6    |
| 1400 `(100, 256, 14)` | 50.7 / **46.6** / 94.4    | **76.7** / 81.6 / 105.1   | **37.4** / 59.5 / 93.4    |
| 1600 `(100, 256, 16)` | 51.4 / **47.8** / 95.3    | 79.3 / **63.9** / 105.2   | **38.1** / 69.1 / 92.4    |
| 2100 `(150, 256, 14)` | 79.1 / **56.3** / 120.9   | 119.4 / **72.7** / 135.9  | **63.6** / 80.4 / 123.1   |
| 3200 `(200, 256, 16)` | 111.3 / **61.9** / 155.3  | 173.5 / **115.5** / 187.8 | 90.8 / 91.9 / 156.1       |
| 6400 `(400, 256, 16)` | 359.1 / **98.1** / 322.1  | 473.1 / **192.8** / 373.8 | 286.2 / **139.2** / 307.1 |
| 6400 `(100, 256, 64)` | 194.3 / **106.8** / 288.6 | 373.2 / **197.7** / 348.1 | 142.7 / **120.0** / 276.7 |

The pure arms cross between 800 and 1400 units, hence `1024`: at 1400
attribution pays 6 % for being parallel, at 800 both reads pay 2× for not
being serial. `update_indexed` + `delete` shows the same picture (serial
/ parallel: 144.8 / 81.4 µs at 400, 67.7 / 60.3 at 800, 198.0 / 95.3 at
1600, 400.6 / 149.7 at 3200).

**Codisp counts trees.** The stateless codisp walk barely moves with `D`
(7.2 µs at `D = 4`, 12.2 µs at `D = 64`), so it fans out on
`num_trees >= 200` (`CODISP_FANOUT_MIN_TREES`), where its own arms cross
(serial / parallel: 4.3 / 16.6 µs at 50 trees, 11.7 / 22.7 at 100, 30.2 /
29.1 at 200, 85.6 / 41.0 at 400).

**Cost.** An update-only loop (warm-up) pays for the shared threshold
between 1024 and ~3200 units: 15.7 µs serial vs 35.1 µs parallel at
`(100, 256, 16)`.

**The update gate is separate, its value is not.** `UPDATE_FANOUT_MIN_WORK`
exists so the update gate can be moved on its own, and it is not moved:
raising it alone to keep `(100, 256, 16)` updates serial would put every
score-then-update stream between the two thresholds on the mixed arm of
the table above (95.3 µs against 47.8 at 1600 units). The serial insert
walk now reclaims evicted slots as it goes instead of collecting them
into a list, and the parallel one merges its per-chunk lists inside the
reduction; neither change is reflected in the figures of this section,
and no row times a stream with both gates raised together. Both
thresholds are to be re-measured on `forest_stream` and `forest_update`
before either value changes.

**Consumer shape** - eBPFsentinel Enterprise runs `D = 14` at 100 trees,
1400 units: parallel for both `update` and `score`, the faster pair in
that row.

Batch entry points (`score_many`, `attribution_many`,
`score_codisp_stateless_many`) parallelise across _points_ and are never
gated.

### Batch scoring

Parallel `score_many` vs serial loop (`D=16`):

| Batch | `score_many` | Serial  | Speedup |
| ----- | ------------ | ------- | ------- |
| 64    | 327 µs       | 1.58 ms | 4.8×    |
| 512   | 2.26 ms      | 11.5 ms | 5.1×    |
| 4096  | 16.8 ms      | 134 ms  | 8.0×    |

Speedup stays at 5-8× on 14 cores - past L3 the per-probe working set
thrashes L1/L2 and workers contend on the LLC-to-DRAM channel.

**Codisp variants** - probe-based (`score_codisp_many`) pre-inserts
probes, shares the leaf-to-root walk, fans out across trees:

| Batch K | `score_codisp_many` | `score_codisp` loop | Speedup |
| ------- | ------------------- | ------------------- | ------- |
| 16      | 1.61 ms             | 2.40 ms             | 1.5×    |
| 64      | 5.14 ms             | 9.62 ms             | 1.9×    |

Gain stays under 2× - insert/delete mutation still scales `K × trees`.
For frozen-baseline batches at any size prefer **`score_codisp_stateless_many`**
(no reservoir mutation, no `O(K)` saturation):

| Workload                              | Time   |
| ------------------------------------- | ------ |
| `score_codisp_stateless` single probe | 9.9 µs |
| `score_codisp_stateless_many` k=16    | 57 µs  |
| `score_codisp_stateless_many` k=64    | 183 µs |
| `score_codisp_stateless_many` k=256   | 607 µs |

Stateless is ~2.2× faster than non-mutating `score()` single-probe (one
leaf-to-root path per tree, serial below 200 trees) and **~28× faster
than mutating batched codisp** (183 µs vs 5.14 ms @ k=64): full NAB eval
in 1.09 s against 12.6 s.

Single probe across shapes, which shows the gate on tree count:

| Config           | Trees | Arm      | Time    |
| ---------------- | ----- | -------- | ------- |
| `(50, 128, 16)`  | 50    | serial   | 4.3 µs  |
| `(100, 256, 4)`  | 100   | serial   | 7.2 µs  |
| `(100, 256, 16)` | 100   | serial   | 9.9 µs  |
| `(100, 256, 64)` | 100   | serial   | 12.2 µs |
| `(200, 256, 16)` | 200   | parallel | 36.7 µs |
| `(400, 256, 16)` | 400   | parallel | 36.1 µs |

### Early termination

Single probe, `score_early_term`:

| Path                                    | Time    |
| --------------------------------------- | ------- |
| `score` (full ensemble)                 | 32 µs   |
| threshold=0.02 (tight)                  | 29 µs   |
| threshold=0.20 (loose, stops ~20 trees) | 4.40 µs |

Loose threshold gives **7.3×** on baseline-dominated traffic; a tight
threshold rarely short-circuits and stays close to a full `score`.

### Delete

| Workload                                   | `trees × D` | Arm      | Time   |
| ------------------------------------------ | ----------- | -------- | ------ |
| `update_indexed + delete` `(50, 128, 16)`  | 800         | serial   | 71 µs  |
| `update_indexed + delete` `(100, 256, 4)`  | 400         | serial   | 148 µs |
| `update_indexed + delete` `(100, 256, 16)` | 1600        | parallel | 80 µs  |
| `update_indexed + delete` `(200, 256, 16)` | 3200        | parallel | 152 µs |

~3× an update at the default shape - bbox recompute up the path + arena
slot release.
Pair with `update_indexed` for probe workflows; otherwise rely on the
reservoir's cheaper amortised eviction.

---

## Forest design decisions

Locality-sorting a batch before `score_many` (Morton key on the leading
dims) was tried and dropped: the sort costs more than the cache gain
(5.69 ms sorted vs 5.10 ms plain at `k=1024, D=16`).

### Packed cut (`u8` dim + `f32` value) - shipped, opt-in

Feature `packed-cut` (off by default) halves the per-internal-node cut
footprint (16 B to 8 B) for tighter L1 fit; caps `D ≤ 256` and quantises
the cut coordinate to `f32`.

- `f32` rounding can push a value sampled in `[lo, hi)` onto `hi` and
  leave the augmented point un-isolated - the sampler pins it back inside
  `[lo, hi)` (`bounding_box::narrow_into_range`).
- Points closer than an `f32` ULP on every dim (un-isolable at the stored
  resolution) collapse onto one leaf as duplicates.
- Snapshots are wire-incompatible with default builds - a version-prefix
  flag makes either build reject the other's payload.

**AUC regression** (real datasets, default `f64` vs packed `f32`,
identical seeds):

| Suite                                      | Cases     | mean \|Δ\| | max \|Δ\| | within ±0.001 |
| ------------------------------------------ | --------- | ---------- | --------- | ------------- |
| NAB `realKnownCause` (23 ablation configs) | 7 series  | **0.000**  | **0.000** | 23/23         |
| TSB-AD-M (`dim ≤ 128`)                     | 113 files | **0.0015** | 0.012     | 89/113 (79 %) |

Deltas are two-signed and the worst single-file swing (0.012 VUS-PR) sits
inside the metric's own run-to-run variance - packed-cut is
**AUC-neutral**. Enable with `--features packed-cut` (or
`anomstream/packed-cut` via the façade) when cut-arena L1 footprint
matters more than exact `f64` parity.

---

## Forest variants

### Dynamic-dim + drift-aware

| Workload                                      | Time  |
| --------------------------------------------- | ----- |
| `DynamicForest::update` active=8 / MAX_D=16   | 22 µs |
| `DriftAwareForest::update` no shadow          | 25 µs |
| `DriftAwareForest::update` with active shadow | 58 µs |

Dynamic zero-pad overhead is tiny (shallower active-8 trees recover it);
the no-shadow wrapper has zero always-on cost; an active shadow runs
primary + shadow sequentially (2.3×).

### Shingled

| Workload                              | Time  |
| ------------------------------------- | ----- |
| `update_scalar` + `score_scalar` D=16 | 50 µs |

≈ update + score + a free ring-buffer push; cost is the downstream forest
ops on the embedded vector.

### Thresholded (TRCF pipeline)

`ThresholdedForest::process` - update + score + EMA + verdict per point:

| Workload                               | Time  |
| -------------------------------------- | ----- |
| `thresholded_process` `(100, 256, 16)` | 54 µs |

≈ `update (26) + score (22)` + ~6 µs EMA/tdigest/threshold logic. Taken
from a run of this group alone: inside the full core run, after every
other group had mutated its forests, it read 72 µs.

---

## Explainability

### Attribution, confidence, forensic

| Workload                                     | Time    |
| -------------------------------------------- | ------- |
| `forensic_baseline` `(100, 256, 4)`          | 13 µs   |
| `forensic_baseline` `(100, 256, 16)`         | 16 µs   |
| `forensic_baseline` `(100, 1024, 16)`        | 70 µs   |
| `FeatureGroups::group_scores` D=16, 3 groups | 28.2 µs |
| `attribution_stability` D=16                 | 41.8 µs |
| `score_with_confidence` D=16                 | 25.4 µs |
| `bootstrap` 4096 pts, `(50, 128)`            | 39.9 ms |

- `forensic_baseline` ≈ `O(live_points × D)` Welford sweep - linear in
  `sample_size`, ~1.2× from D 4 to 16.
- `group_scores` ≈ attribution + O(D) post-reduce.
- `attribution_stability` ≈ 1.3× attribution; `score_with_confidence`
  ≈ 1.1× score (non-parallel - needs per-tree outputs in order).
- `bootstrap` ~100 k pts/s on the reduced forest, linear in point count;
  at 800 units its forest walks stay serial.

### SAGE Shapley attribution

| Workload                                         | Time   |
| ------------------------------------------------ | ------ |
| `SageEstimator::explain` D=16, K=64, `(50, 128)` | 8.7 ms |

`K · D × forest_score` - SOC triage / forensic replay, not per-alert.

### Persistence roundtrip

| Workload                        | Time    |
| ------------------------------- | ------- |
| `to_bytes` `(100, 256, D=16)`   | 2.59 ms |
| `from_bytes` `(100, 256, D=16)` | 3.16 ms |

Measured on persistence format version 4, 2.6 MB postcard payload;
tree rehydration dominated deserialise. Version 5 writes every arena
slot in full, unused ones included, so both the timings and the payload
size are to be re-measured.

---

## Companion primitives

`D=16`, no forest involvement. Promoted from the enterprise ML layer into
`anomstream-core` for OSS reuse.

### Per-feature detectors

| Workload                                             | Time                     | Throughput          |
| ---------------------------------------------------- | ------------------------ | ------------------- |
| `OnlineStats::update` (Welford, hot)                 | 5.3 ns                   | ~190 M/s            |
| `OnlineStats::update` (cold, 32-loop)                | 74 ns                    | ~14 M/s             |
| `OnlineStats::variance` / `std_dev` read             | 0.2 ns                   | ~5 G/s              |
| `Normalizer<16>::transform` None / ZScore / MinMax   | 3.4 / 7.2 / 15.3 ns      | ~294 / 139 / 65 M/s |
| `Normalizer<16>::fit` 1024 samples                   | 8.2 µs                   | per-batch           |
| `PerFeatureEwma<16>::observe` warmed / spike / cold  | 128 ns / 96 ns / 1.58 µs | ~7.8 / 10 M/s       |
| `PerFeatureCusum<16>::observe` stable / below / trip | 35 / 67 / 80 ns          | ~28 / 15 / 12 M/s   |

- `Normalizer::None` (3.4 ns) is the memcpy baseline; ZScore adds
  centre+scale, MinMax adds the range clamp.
- EWMA spike < warmed: the zero-variance branch returns `f64::MAX` and
  skips the sqrt.
- CUSUM stable < below-threshold: settled sums skip the `max(0, …)`.

### Sketches

| Workload                                            | Time          | Throughput       |
| --------------------------------------------------- | ------------- | ---------------- |
| `CountMinSketch::increment` / `estimate` w=2048 d=4 | 63 / 59 ns    | ~16 M/s          |
| `CountMinSketch::reset` w=2048 d=4                  | 770 ns        | 64 KiB zero-fill |
| `BloomFilter::insert_bytes` n=1k p=0.01             | 26.4 ns       | ~38 M/s          |
| `BloomFilter::insert_hash` n=100k p=0.01            | 16.9 ns       | ~59 M/s          |
| `BloomFilter::contains_bytes` n=100k p=0.01         | 27.3 ns       | ~37 M/s          |
| `BloomFilter::union` two n=10k filters              | 213 ns        | per-merge        |
| `HyperLogLog::add_bytes` / `add_hash` p=12          | 10.8 / 2.7 ns | ~93 / 377 M/s    |
| `HyperLogLog::estimate` after 100k, p=12            | 15.6 µs       | query-only       |
| `HyperLogLog::merge` two p=12                       | 1.43 µs       | per-merge        |
| `SpaceSaving::observe` hot / evict, K=128           | 7.9 / 590 ns  | ~126 / 1.7 M/s   |
| `SpaceSaving::top_k(10)` from 1024 keys             | 4.7 µs        | per-query        |

- CMS increment ≈ estimate (both hash twice over 4 rows).
- `_hash` Bloom/HLL paths skip the `SipHash` call; `contains` miss-path
  probes every hash, positive lookups short-circuit; `union` scales with
  `m` not `n`.
- SpaceSaving hot ≪ evict: evict pays an `O(K)` min-scan; tables stabilise
  under heavy-hitter load so the hot path dominates.

### Quantiles / histograms

| Workload                             | Time   | Throughput |
| ------------------------------------ | ------ | ---------- |
| `TDigest::record`                    | 49 ns  | ~20 M/s    |
| `TDigest::quantile(0.99)` after 100k | 47 ns  | query-only |
| `ScoreHistogram::record`             | 5.2 ns | ~194 M/s   |

TDigest amortises compaction into the 10×-compression buffer flush;
ScoreHistogram is a bin-index + increment.

### Drift detectors

| Workload                                   | Time    | Throughput |
| ------------------------------------------ | ------- | ---------- |
| `MetaDriftDetector::observe` (CUSUM)       | 7.8 ns  | ~128 M/s   |
| `FeatureDriftDetector::observe` D=16/10bin | 88 ns   | ~11 M/s    |
| `FeatureDriftDetector::psi()` D=16/10bin   | 1.16 µs | query-only |
| `AdwinDetector::update` cap=4096           | 26.5 µs | ~38 k/s    |

ADWIN's `O(N)` prefix-sum dominates at cap=4096 - **not** per-packet
material. Run it on the score stream (one update per alert) or use
`MetaDriftDetector` (8 ns) instead.

---

## SOC / triage layer

### Clustering, calibration, ensemble, audit

| Workload                                          | Time              | Throughput          |
| ------------------------------------------------- | ----------------- | ------------------- |
| `LshAlertClusterer::hash_divector` D=16           | 68 ns             | ~14.7 M/s           |
| `LshAlertClusterer::observe` D=16                 | 87 ns             | ~11.5 M/s           |
| `AlertClusterer::observe` D=16 window=32 (cosine) | 360 ns            | ~2.8 M/s            |
| `PotDetector::record` / `p_value` post-freeze     | 47 / 7.7 ns       | ~21 / 130 M/s       |
| `PlattCalibrator::fit` 2048 samples               | 715 µs            | offline             |
| `PlattCalibrator::calibrate` single score         | 11.7 ns           | ~86 M/s             |
| `ensemble::fisher_combine` k=8 / 32 / 128         | 43 / 161 / 647 ns | ~23 / 6.2 / 1.5 M/s |
| `FeedbackStore::label` capacity=256               | 15 ns             | ~66 M/s             |
| `FeedbackStore::adjust` 512 labels, D=16          | 4.2 µs            | ~240 k/s            |
| `AuditChain::append` D=4 (HMAC-SHA256 + postcard) | 410 ns            | ~2.4 M/s            |
| `verify_audit_chain` 256 entries D=4              | 118 µs            | ~460 ns/entry       |

- LSH `observe` (87 ns, zero-alloc) is ~4× faster than cosine
  `AlertClusterer` at window=32 - prefer LSH at MSSP volume (>10k/min).
- SPOT `p_value` ~6× faster than `record` (closed-form GPD survival on
  cached γ, σ); Platt `calibrate` is two floats + a σ.
- `fisher_combine` ~5 ns/p-value (Kahan sum + χ² tail).
- FeedbackStore `adjust` scales with stored labels (Gaussian-kernel sum).

### Tenant pool at scale

Each tenant `D=4` / `(50, 64)`, warmed 128 samples:

| N   | `similarity_matrix` | `score_across_tenants` | `most_similar_top5` |
| --- | ------------------- | ---------------------- | ------------------- |
| 32  | 36 µs               | 108 µs                 | 0.29 µs             |
| 128 | 98 µs               | 397 µs                 | 1.08 µs             |
| 512 | 558 µs              | 2.29 ms                | 4.77 µs             |

`N` from 32 to 512 (16×): `similarity_matrix` (O(N²) parallel) ~16×,
`score_across_tenants` (O(N)) 21×, `most_similar_top5` (O(N·log k)) 16×

- rayon hides the quadratic until core saturation.

A first-seen tenant arriving at a full pool (`churn_new_tenant`: LRU
scan, eviction, factory build, one update; tenants `D=4` / `(50, 64)`):

| Pool size | Time    |
| --------- | ------- |
| 32        | 18.7 µs |
| 512       | 36.9 µs |
| 4096      | 40.5 µs |

The LRU victim is found by a linear scan, and this is what it costs:
going from 512 to 4096 tenants, eight times the entries, adds 3.6 µs,
so the scan is under a tenth of the arrival at the largest size. The
step from 32 to 512 is the working set leaving cache, not the scan. An
indexed LRU would charge every access to save a few microseconds on an
arrival that already builds a whole forest, so the scan stays.

---

## Hot-path ingress

Per-call overhead on the classifier hot path:

| Workload                                                 | Time          | Throughput     |
| -------------------------------------------------------- | ------------- | -------------- |
| `UpdateSampler::accept_stride` keep=8                    | 11.4 ns       | ~88 M/s        |
| `UpdateSampler::accept_hash` unkeyed / keyed keep=8      | 7.4 / 11.3 ns | ~135 / 88 M/s  |
| `UpdateSampler::accept_hash` 8 threads, one sampler      | 19.8 ns       | ~50 M/s/thread |
| `PrefixRateCap::check_and_record` 100/1s unkeyed / keyed | 9.9 / 12.4 ns | ~101 / 81 M/s  |
| `PrefixRateCap::check_and_record` 8 threads, one cap     | 38 ns         | ~26 M/s/thread |
| `update_channel::try_enqueue` cap=4096 (+ drain)         | 152 ns        | ~6.6 M/s       |
| `update_channel::try_enqueue` 8 producers, one channel   | 1.2-1.5 µs    | lock-bound     |
| `metrics::default_sink()` shared-Arc clone               | 9.7 ns        | ~103 M/s       |

- `accept_hash` beats `accept_stride` (skips the counter atomic; admission
  is multiply + mod). Keyed adds ~4 ns of `SipHash-1-3`; a keyed
  `PrefixRateCap` pays the same hash on its bucket index, ~2.5 ns.
- `PrefixRateCap` 9.9 ns reflects the Acquire-load short-circuit on the
  valid-window case + batched metrics (1 sink call / 64 ops); the CAS
  loop fires once per window roll, not per packet. Buckets are
  `#[repr(C, align(64))]` (16 KiB) to avoid false sharing.
- The lifetime counters are striped across sixteen padded cache lines,
  one per thread, and summed on read: eight threads on one sampler or
  one rate cap cost 20 and 38 ns a call against 209 and 257 ns for a
  single shared counter. A single thread pays a few tenths of a
  nanosecond for the stripe lookup.
- Channel throughput is `sync_channel`-lock-bound; 6.6 M/s per producer
  covers typical TC/XDP rates. Eight producers on one channel queue on
  its lock, which the striped counters do not change.

---

## Matrix profile

`MatrixProfile::compute` - exact STOMP discord/motif, `O(n²)` time,
`O(n)` memory:

| Workload                                   | Time    |
| ------------------------------------------ | ------- |
| `compute` n=1024, window=32                | 3.0 ms  |
| `compute` n=2048, window=64                | 11.9 ms |
| `compute` n=4096, window=128               | 47.4 ms |
| `discord_topk(5)` cached n=2048, window=64 | 22.5 µs |

Scaling matches `O(n²)` (doubling n ≈ 4× cost); window affects only the
seed column. `discord_topk` is trivial once cached - reuse the profile.
Use as a forensic complement to `ShingledForest`: the online path flags a
region, STOMP gives the exact discord inside it.

---

## Detection quality

### NAB `realKnownCause`

Same embedding pipeline (32-lag, warm-phase z-score, EMA α=0.02), 15 %
warm, 100 trees × 256 sample. Three scoring APIs:

| File                                   | `score()` | `score_codisp()` | `…_stateless()` | rrcf  | AWS Java  |
| -------------------------------------- | --------- | ---------------- | --------------- | ----- | --------- |
| `ambient_temperature_system_failure`   | 0.805     | **0.813**        | 0.793           | 0.734 | 0.786     |
| `cpu_utilization_asg_misconfiguration` | **0.976** | 0.969            | 0.963           | 0.849 | 0.906     |
| `ec2_request_latency_system_failure`   | 0.684     | **0.706**        | 0.621           | 0.481 | 0.482     |
| `machine_temperature_system_failure`   | **0.933** | 0.817            | 0.815           | 0.880 | 0.883     |
| `nyc_taxi`                             | **0.647** | 0.636            | 0.623           | 0.571 | 0.540     |
| `rogue_agent_key_hold`                 | **0.797** | 0.198            | 0.181           | 0.535 | 0.633     |
| `rogue_agent_key_updown`               | 0.501     | 0.579            | 0.563           | **0.657** | 0.542     |
| **weighted aggregate**                 | **0.823** | 0.776            | 0.763           | 0.748 | 0.757     |

`score()` (0.823) leads `score_codisp()` (0.776), AWS Java (0.757) and
rrcf (0.748); stateless codisp (0.763) costs no reservoir mutation.
`core/tests/nab.rs` pins the `score()` floor at 0.80 and the two codisp
floors at 0.70.

**Ablation** (`core/examples/nab_ablation.rs`, same corpus):

| Config                                  | Aggregate AUC |
| --------------------------------------- | ------------- |
| baseline (lag=8, raw score)             | 0.757         |
| lag=32                                  | 0.797         |
| lag=32 + diff                           | 0.587         |
| lag=32 + zscore                         | 0.798         |
| lag=32 + zscore + smooth(0.05)          | 0.827         |
| **lag=32 + zscore + smooth(0.02)**      | **0.823**     |
| trcf-online D=32                        | 0.322         |
| probe-score D=8 (naive hack)            | 0.757         |
| **codisp D=32 + zscore + smooth(0.02)** | **0.776**     |

- Longer embedding helps (+0.040). Warm-phase z-score is neutral on
  `score()` here (+0.001) and worth +0.013 on codisp; RCF cuts are
  range-weighted, so un-normalised dims let one channel dominate.
- EMA smoothing (α between 0.02 and 0.05, half-life 14 to 35) cuts
  noise (+0.025).
- Differencing regresses - NAB's signal is in absolute values.
- TRCF-online collapses (0.80 to 0.32): the EMA threshold adapts up during
  multi-day windows. Frozen baseline is correct for NAB.
- The naive update, score, delete hack gains nothing over the bare
  baseline (0.757 both); proper codisp walks leaf to root then deletes.

### TSB-AD-M (multivariate)

200 series across 16 source datasets, per-point labels, native
multivariate. Per-dim z-score on the `tr_<N>` split, frozen baseline,
EMA α=0.02, forest `(100, 256)`, seed 2026. Const-generic whitelist covers
192/200 files (96 %); eight D=248 files skipped. Point-wise ROC-AUC
weighted by positive count:

| Source dataset         | Files             | `score()` | `score_codisp()` | `…_stateless()` | AWS Java  |
| ---------------------- | ----------------- | --------- | ---------------- | --------------- | --------- |
| Genesis                | 1                 | 0.971     | 0.991            | **0.994**       | 0.982     |
| SMAP                   | 27                | 0.803     | **0.823**        | 0.716           | 0.805     |
| SMD                    | 22                | **0.811** | 0.760            | 0.752           | 0.806     |
| MSL                    | 16                | **0.764** | 0.746            | 0.599           | 0.762     |
| SVDB                   | 31                | **0.787** | 0.737            | 0.779           | 0.757     |
| LTDB                   | 5                 | 0.756     | 0.755            | **0.758**       | 0.755     |
| Exathlon               | 27                | 0.765     | 0.894            | **0.996**       | 0.865     |
| MITDB                  | 13                | 0.624     | **0.678**        | 0.609           | 0.660     |
| PSM                    | 1                 | **0.631** | 0.595            | 0.613           | 0.611     |
| CATSv2                 | 6                 | 0.542     | **0.547**        | 0.496           | **0.547** |
| CreditCard             | 1                 | **0.700** | 0.679            | 0.658           | 0.693     |
| Daphnet                | 1                 | **0.945** | 0.885            | 0.926           | 0.944     |
| GECCO                  | 1                 | 0.625     | 0.523            | **0.753**       | 0.594     |
| GHL                    | 25                | 0.414     | 0.461            | **0.572**       | 0.419     |
| OPPORTUNITY            | 8 (skipped D=248) | -         | -                | -               | 0.298     |
| SWaT                   | 2                 | **0.831** | 0.825            | 0.659           | 0.825     |
| TAO                    | 13                | 0.470     | 0.453            | **0.487**       | 0.471     |
| **aggregate weighted** | **192 / 200**     | 0.716     | **0.768**        | 0.749           | 0.753     |

- `score()` - expected inverse depth, rayon-parallel, full scan; the
  hot-path API, **0.716**. Floor pinned at 0.68 (regression guard, not a
  quality claim).
- `score_codisp()` - probe-based, stride-capped to 50 k eval rows/file;
  leads aggregate **0.768** vs AWS Java 0.753.
- `score_codisp_stateless()` - no mutation, full eval stream, preserves
  the frozen baseline at scale; **0.749**, 0.004 below AWS Java.

Caveats: this is point-wise ROC-AUC; the official leaderboard ranks on
**VUS-PR** (now in-crate, `core/examples/tsb_ad_m_eval.rs`). RCF is classical -
transformer SOTA wins on heavy-physics datasets (SWaT, Daphnet, GECCO)
where the signature is higher-order cross-channel; RCF stays competitive
where per-dim statistical drift dominates (Genesis/SMAP/MSL/SVDB).

### External baselines (synthetic)

10k points, `D=16`, 1 % outliers, 30 % warm / 70 % eval, frozen baseline,
5-seed variance (2026-2030), mean ± stddev (CV in parens):

| Impl                                        | Backend             | Updates/s            | Scores/s                | AUC       |
| ------------------------------------------- | ------------------- | -------------------- | ----------------------- | --------- |
| `anomstream-core` `score()` (1 seed)        | Rust, rayon         | **31 500**           | **197 900**             | 1.000     |
| `anomstream-core` `score_codisp()` (1 seed) | Rust, parallel walk | -                    | 8 150                   | 1.000     |
| `anomstream-core` `score()` (5-seed)        | Rust, rayon         | 17 500 ± 1 240 (7 %) | 125 900 ± 1 840 (1.5 %) | 1.000 ± 0 |
| `randomcutforest-java` 4.4.0                | JVM 26, cold        | 2 090 ± 134 (6 %)    | 8 870 ± 415 (5 %)       | 1.000 ± 0 |
| `rrcf` 0.4.4                                | Python + NumPy      | 73 ± 3 (4 %)         | 94 150 ± 4 840 (5 %)    | 0.992 ± 0 |
| `sklearn.IsolationForest`                   | NumPy + Cython      | batch-only           | 136 300 ± 2 450 (2 %)   | 1.000 ± 0 |

The two `score()` rows are separate runs: the single-seed row is one
run, the 5-seed row is the mean the ratios below are computed from.

- **Updates**: ~8.4× faster than AWS Java, ~240× faster than rrcf, well
  outside the 5-7 % noise floor.
- **Scores (fast path)**: sklearn edges `score()` by 8 % (~3σ); rrcf
  trails ~25 %, AWS Java ~14×.
- **Scores (codisp)**: mutating per probe, ~8 k/s, ~25× slower than
  `score()`; matches the rrcf semantic - SOC triage, not hot path.
- **AUC**: identical within precision (0.992 rrcf, 1.000 others).

Ratios are portable; absolutes move with thermal state. This table
predates the current threshold and toolchain (the Java, rrcf and
scikit-learn baselines are not installed on the reference machine); the
NAB and TSB-AD-M tables above are current.

### Reproduce

```bash
# Every path below is relative to core/
cd core

# Synthetic baselines: the commands are in scripts/synthetic/README.md

# NAB
git clone --depth 1 https://github.com/numenta/NAB.git /opt/nab
RCF_NAB_PATH=/opt/nab cargo test --test nab --all-features -- --ignored --nocapture
python3 scripts/nab/bench_rrcf_nab.py --nab /opt/nab
java -cp "scripts/nab:/tmp/aws-rcf/randomcutforest-core-4.4.0.jar" RcfBenchNab /opt/nab

# TSB-AD-M
scripts/tsb_ad/fetch.sh /tmp/tsb-ad
RCF_TSB_AD_M_PATH=/tmp/tsb-ad/TSB-AD-M \
    cargo test --release --test tsb_ad_m --all-features -- --ignored --nocapture
javac -cp /tmp/aws-rcf/randomcutforest-core-4.4.0.jar scripts/tsb_ad/RcfBenchTsbAd.java
java -cp scripts/tsb_ad:/tmp/aws-rcf/randomcutforest-core-4.4.0.jar \
    RcfBenchTsbAd /tmp/tsb-ad/TSB-AD-M 50000
```
