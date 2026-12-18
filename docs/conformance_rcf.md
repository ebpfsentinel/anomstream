# Conformance to the AWS Random Cut Forest

`anomstream-core` enforces at build time the hyperparameter bounds
documented by AWS, from SageMaker (`feature_dim`, `num_trees`,
`num_samples_per_tree`, the `3σ` threshold) and from the Java library
`randomcutforest-by-aws` (`time_decay`, `initial_accept_fraction`). Beyond these invariants the library does not
aim for bit-exact parity with
[aws/random-cut-forest-by-aws](https://github.com/aws/random-cut-forest-by-aws) -
feature evolution is driven by eBPFsentinel Enterprise needs.

Regression test: `core/tests/aws_conformance.rs` pins every row below.

| AWS specification                                            | `anomstream-core` mapping                                                                                              |
| ------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| `feature_dim ∈ [1, 10000]`                                   | const-generic `D`, validated by `ForestBuilder::build`                                                                 |
| `num_trees ∈ [50, 1000]`, default `100`                      | enforced by `ForestBuilder`                                                                                            |
| `num_samples_per_tree ∈ [1, 2048]`, default `256`            | enforced by `ForestBuilder`                                                                                            |
| `time_decay = 0.1 / sample_size`                             | resolved by `ForestBuilder`; pass `.time_decay(0.0)` to disable                                                        |
| `initial_accept_fraction ∈ [0, 1]`, default `1.0` (disabled) | `ForestBuilder::initial_accept_fraction` - pass `0.125` to match AWS `CompactSampler`                                  |
| Reservoir sampling without replacement                       | `sampler::ReservoirSampler`                                                                                            |
| Score = average across trees (isolation depth)               | `forest::RandomCutForest::score` (fast, non-mutating, parallel)                                                        |
| Collusive-displacement score (AWS Java / rrcf default)       | `forest::RandomCutForest::score_codisp` (probe-based, mutating) or `score_codisp_stateless` (non-mutating, drift-free) |
| Anomaly threshold `≥ 3σ` from mean                           | `ThresholdedForest` (default `z_factor = 3.0`), else caller responsibility                                             |

Extensions beyond the AWS signature:

- `ForestBuilder::feature_scales([f64; D])` - per-dim pre-scaling
  applied before any hot-path call. `1 / stddev[d]` gives
  unit-variance normalisation without a separate caller pass.
- `ThresholdedForest` - adaptive threshold on top of the bare
  forest, inspired by AWS's `TRCF` in `randomcutforest-parkservices`
  but kept light (no short/long duality, no near-threshold
  heuristics). Builder `z_factor`, `min_threshold`,
  `min_observations`, `score_decay`. Two `ThresholdMode` variants:
  legacy `ZSigma { z_factor }` (`μ + z·σ` on EMA) or new
  `Quantile { p }` (streaming `TDigest` p99/p99.9) - the latter is
  the recommended path because isolation-depth scores are
  right-skewed, not Gaussian. Opt in via
  `ThresholdedForestBuilder::quantile_threshold(p)`.
- `forensic_baseline(&point)` - repurposes the AWS `ImputeVisitor`
  concept as a per-dim _"what would this have looked like under
  the live baseline?"_ SOC triage helper. Returns raw-space
  `expected / stddev / delta / zscore`.
- `score_early_term` - sequential early-termination scoring on
  converged per-tree means, cuts latency on easy points.
- `score_codisp` - probe-based codisp walk (insert → walk leaf
  → root accumulating `max(sibling.mass / subtree.mass)` per
  level → delete). Matches AWS Java / rrcf scoring semantic;
  ~25× slower than `score()` post the rayon-per-tree parallel
  walk + delete refactor. On NAB `realKnownCause` it lifts
  aggregate AUC 0.719 → 0.776. Mutates the reservoir per probe,
  so the baseline drifts on long streams; see
  `score_codisp_stateless`.
- `score_codisp_stateless` - non-mutating codisp estimate via
  root → leaf descent along stored cuts,
  `max(sibling_mass / subtree_mass)` per depth. Takes `&self`, rayon-parallel across
  trees, preserves the frozen-baseline promise exactly (zero
  reservoir churn). Aggregate AUC 0.763 on NAB, 0.751 on
  TSB-AD-M - ~0.01-0.02 below the mutating variant, ~12×
  faster on NAB (1.09 s full corpus vs 12.6 s).
- `score_codisp_many` / `score_codisp_stateless_many` - batched
  variants. The mutating `_many` pre-inserts all probes, shares
  the walk cache, then bulk-deletes (saturates reservoir past
  batch ≥ sample_size). The stateless `_many` maps over probes
  in parallel, handles arbitrary batch sizes, zero drift.
- `score_and_attribution` - fused single-walk producing
  `(AnomalyScore, DiVector)` - ~40 % faster than calling
  `score` + `attribution` back-to-back.
- `score_with_confidence` - mean + per-tree dispersion
  (`stddev`, `stderr`), `ci95()` / `ci(z)` helpers for Gaussian
  confidence intervals.
- `DynamicForest<MAX_D>` (`dynamic_forest`) - runtime-dim wrapper
  for heterogeneous multi-tenant / MSSP deployments. Zero-pads
  inputs shorter than `MAX_D`; preserves the const-generic
  hot-path semantics.
- `AdwinDetector` + `DriftAwareForest` (`adwin` + `drift_aware`
  modules) - ADWIN adaptive-window change-point detector (Bifet
  SDM 2007) + shadow-forest swap policy for drift recovery.
  Closes the "PSI fires Alert but baseline stays stale" gap: on
  trigger, spawn a shadow forest; swap atomically after
  `shadow_warmup` observations. `min_primary_age` anti-flap guard.
- `ShingledForest<D>` - scalar-stream wrapper with internal
  ring-buffer shingling. Captures temporal autocorrelation that
  bare isolation depth misses on periodic / dwell / beaconing
  signals. Matches the shape of AWS Java `RotateShingle`; fixes
  NAB `rogue_agent_key_hold` / SWaT contextual-anomaly floors.
- `RandomCutForest::score_trimmed` - robust ensemble aggregator
  that drops the extreme per-tree scores before averaging.

The rest of the workspace (per-feature and score-level detectors,
sketches, SOC triage, hot-path ingress) has no AWS counterpart; it
is catalogued in [features.md](features.md), and its adversarial
model in [threat_model.md](threat_model.md).

Deliberately absent from `anomstream-core` (out of scope for streaming
network anomaly detection):

- Density estimation (AWS `density()`)
- Forecasting (AWS `RCFCaster`)
- Near-neighbor list (AWS `near_neighbor_list()`)
- Internal shingling + rotation
- GLAD locally adaptive variant
- Label / Attribute generics (`AugmentedRCF`)
