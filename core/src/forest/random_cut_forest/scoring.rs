//! Read side of the forest: every scoring and attribution entry point.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;

use super::RandomCutForest;
#[cfg(feature = "parallel")]
use super::fanout::{codisp_fan_out_pays, fan_out_pays};
#[cfg(feature = "std")]
use super::walks::codisp_many_walks_all_trees;
use super::walks::{
    attribution_aggregate, codisp_stateless_aggregate, codisp_walk_all_trees, score_aggregate,
    score_attribution_aggregate,
};
use crate::domain::{AnomalyScore, DiVector};
use crate::early_term::{EarlyTermConfig, EarlyTermScore};
use crate::error::{RcfError, RcfResult};
use crate::tree::PointAccessor;
use crate::visitor::ScalarScoreVisitor;

#[cfg(feature = "std")]
std::thread_local! {
    /// Reusable per-tree score buffer for
    /// [`RandomCutForest::score_trimmed`]. Kept thread-local so
    /// per-packet scoring on hot paths does not allocate - every
    /// call `.clear()`s the existing buffer and reuses its capacity.
    /// The buffer is untyped (`f64`) and not tied to `D`, so a
    /// single-thread application driving forests of different `D`
    /// sizes shares one backing allocation.
    static TRIMMED_SCRATCH: core::cell::RefCell<Vec<f64>> =
        const { core::cell::RefCell::new(Vec::new()) };
}

impl<const D: usize> RandomCutForest<D> {
    /// Score `point` with an early-termination guard - walk trees
    /// sequentially, break as soon as the running per-tree mean
    /// has converged tightly enough (standard error of the mean
    /// relative to `|mean|` drops below
    /// [`EarlyTermConfig::confidence_threshold`]).
    ///
    /// Cuts inline detection latency on "obvious" points (clearly
    /// in-baseline or clearly anomalous) by 30-50 % on typical
    /// forests. Ambiguous points walk every tree - the method
    /// degrades gracefully to the full-ensemble answer when the
    /// per-tree scores disagree.
    ///
    /// Sequential by design - parallel rayon fold cannot short-
    /// circuit, so the early-term path deliberately bypasses the
    /// parallel score aggregator. Callers that want the full
    /// ensemble answer should stay with [`Self::score`].
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] when `point` contains a non-finite
    ///   component.
    /// - [`RcfError::EmptyForest`] when no tree currently holds a
    ///   leaf.
    /// - [`RcfError::InvalidConfig`] when `config.validate` rejects
    ///   the supplied early-term configuration.
    #[must_use = "detector output should be checked - dropping it silently usually indicates a logic bug"]
    pub fn score_early_term(
        &self,
        point: &[f64; D],
        config: EarlyTermConfig,
    ) -> RcfResult<EarlyTermScore> {
        use crate::visitor::ScalarScoreVisitor;

        self.ensure_finite_metered(point)?;
        config.validate()?;
        let scaled = self.scale_point_copy(point);
        let probe: &[f64; D] = &scaled;

        // Welford online mean/variance: stop walking once
        // stderr/|mean| drops below the configured threshold.
        let mut mean = 0.0_f64;
        let mut m2 = 0.0_f64;
        let mut n: usize = 0;
        let mut stderr = 0.0_f64;
        let mut early = false;
        let trees_available = self.trees.len();

        for (tree, _, _) in &self.trees {
            let Some(root) = tree.root() else {
                continue;
            };
            let mass = tree.store().view(root)?.mass();
            let visitor = ScalarScoreVisitor::new(mass);
            let x: f64 = tree.traverse(probe, &self.point_store, visitor)?.into();

            n = n.saturating_add(1);
            #[allow(clippy::cast_precision_loss)]
            let n_f = n as f64;
            let delta = x - mean;
            mean += delta / n_f;
            let delta2 = x - mean;
            m2 += delta * delta2;

            if n >= config.min_trees && n >= 2 {
                #[allow(clippy::cast_precision_loss)]
                let variance = m2 / (n - 1) as f64;
                #[allow(clippy::cast_precision_loss)]
                let stderr_now = (variance / n as f64).sqrt();
                stderr = stderr_now;
                let denom = mean.abs().max(f64::EPSILON);
                if stderr_now / denom < config.confidence_threshold {
                    early = true;
                    break;
                }
            }
        }

        if n == 0 {
            return Err(RcfError::EmptyForest);
        }

        let score = AnomalyScore::new(mean.max(0.0))?;
        #[cfg(feature = "std")]
        {
            use crate::metrics::names;
            self.metrics
                .observe_histogram(names::SCORE_OBSERVATION, f64::from(score));
            #[allow(clippy::cast_precision_loss)]
            self.metrics
                .observe_histogram(names::EARLY_TERM_TREES, n as f64);
            if early {
                self.metrics.inc_counter(names::EARLY_TERM_STOPPED_TOTAL, 1);
            }
        }
        Ok(EarlyTermScore {
            score,
            trees_evaluated: n,
            trees_available,
            stderr,
            early_stopped: early,
        })
    }

    /// Score `point` as an anomaly. Higher = more anomalous.
    ///
    /// The score is the expected inverse depth at which a random cut
    /// isolates the point, averaged over the trees and multiplied by
    /// `log2(sample + 1)`, as the AWS reference implementation
    /// computes it: a point the forest finds ordinary scores at or below
    /// `1`, a point isolated at the root scores `log2(sample + 1)`.
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] when `point` contains a non-finite component.
    /// - [`RcfError::EmptyForest`] when no tree currently holds any leaf.
    #[must_use = "detector output should be checked - dropping it silently usually indicates a logic bug"]
    pub fn score(&self, point: &[f64; D]) -> RcfResult<AnomalyScore> {
        self.ensure_finite_metered(point)?;
        let scaled = self.scale_point_copy(point);
        let point = &scaled;

        #[cfg(feature = "parallel")]
        let (total, count) = if let Some(p) = self
            .pool
            .as_deref()
            .filter(|_| fan_out_pays(self.trees.len(), D))
        {
            p.install(|| score_aggregate(&self.trees, &self.point_store, point))?
        } else {
            score_aggregate(&self.trees, &self.point_store, point)?
        };

        #[cfg(not(feature = "parallel"))]
        let (total, count) = score_aggregate(&self.trees, &self.point_store, point)?;

        if count == 0 {
            return Err(RcfError::EmptyForest);
        }

        #[allow(clippy::cast_precision_loss)]
        let mean = total / count as f64;
        let score = AnomalyScore::new(mean.max(0.0))?;
        #[cfg(feature = "std")]
        self.metrics
            .observe_histogram(crate::metrics::names::SCORE_OBSERVATION, f64::from(score));
        Ok(score)
    }

    /// Trimmed-mean variant of [`Self::score`] - sorts per-tree
    /// scores, drops the top and bottom `trim_fraction` fraction,
    /// averages the middle `1 - 2·trim_fraction`. Robust against
    /// single-tree poisoning: an adversary who manages to move one
    /// tree's score to the extreme tails (MITRE ATLAS
    /// `AML.T0020` - reservoir poisoning) sees their contribution
    /// trimmed out, capping the blast radius on the ensemble mean.
    ///
    /// Typical `trim_fraction` values: `0.10` (drop 10 %/10 %)
    /// mirrors the standard "10 % trimmed mean" used in robust
    /// statistics; `0.25` (drop 25 %/25 %) is a heavier cut.
    /// `0.0` degrades to [`Self::score`].
    ///
    /// Always walks every tree so the sort has a complete sample.
    /// Cost is `O(T log T)` on top of the score fan-out, negligible
    /// vs the tree walks themselves.
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] on non-finite input.
    /// - [`RcfError::EmptyForest`] when no tree holds any leaf.
    /// - [`RcfError::InvalidConfig`] when
    ///   `trim_fraction ∉ [0.0, 0.5)`.
    #[must_use = "detector output should be checked - dropping it silently usually indicates a logic bug"]
    pub fn score_trimmed(&self, point: &[f64; D], trim_fraction: f64) -> RcfResult<AnomalyScore> {
        if !(0.0..0.5).contains(&trim_fraction) || !trim_fraction.is_finite() {
            return Err(RcfError::InvalidConfig(
                format!("score_trimmed: trim_fraction must be in [0.0, 0.5), got {trim_fraction}")
                    .into(),
            ));
        }
        self.ensure_finite_metered(point)?;
        let scaled = self.scale_point_copy(point);
        let probe: &[f64; D] = &scaled;

        // Under `std` we reuse a thread-local scratch buffer so
        // per-call scoring on a per-packet hot path does not
        // allocate; under `no_std` we fall back to a fresh `Vec`.
        #[cfg(feature = "std")]
        let score = {
            TRIMMED_SCRATCH.with(|cell| -> RcfResult<AnomalyScore> {
                let mut samples = cell.borrow_mut();
                samples.clear();
                samples.reserve(self.trees.len());
                self.collect_trimmed_samples(probe, &mut samples)?;
                Self::reduce_trimmed(&mut samples, trim_fraction)
            })?
        };
        #[cfg(not(feature = "std"))]
        let score = {
            let mut samples: Vec<f64> = Vec::with_capacity(self.trees.len());
            self.collect_trimmed_samples(probe, &mut samples)?;
            Self::reduce_trimmed(&mut samples, trim_fraction)?
        };

        #[cfg(feature = "std")]
        self.metrics
            .observe_histogram(crate::metrics::names::SCORE_OBSERVATION, f64::from(score));
        Ok(score)
    }

    /// Walk every tree once and push the per-tree anomaly score
    /// into `samples`. Factored out so both the TLS-scratch and
    /// `no_std`-fallback paths share it.
    fn collect_trimmed_samples(&self, probe: &[f64; D], samples: &mut Vec<f64>) -> RcfResult<()> {
        for (tree, _, _) in &self.trees {
            let Some(root) = tree.root() else {
                continue;
            };
            let mass = tree.store().view(root)?.mass();
            let visitor = ScalarScoreVisitor::new(mass);
            let s = tree.traverse(probe, &self.point_store, visitor)?;
            samples.push(f64::from(s));
        }
        Ok(())
    }

    /// Sort, trim `trim_fraction` at each tail, and average the
    /// remaining slice. Non-borrowing helper so the TLS-scratch
    /// guard's lifetime stays tight.
    fn reduce_trimmed(samples: &mut [f64], trim_fraction: f64) -> RcfResult<AnomalyScore> {
        if samples.is_empty() {
            return Err(RcfError::EmptyForest);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let trim_count = ((samples.len() as f64) * trim_fraction).floor() as usize;
        let lo = trim_count;
        let hi = samples.len().saturating_sub(trim_count);
        if hi <= lo {
            return Err(RcfError::InvalidConfig(
                "score_trimmed: trim_fraction too large for tree count".into(),
            ));
        }
        let slice = &samples[lo..hi];
        #[allow(clippy::cast_precision_loss)]
        let mean = slice.iter().sum::<f64>() / slice.len() as f64;
        AnomalyScore::new(mean.max(0.0))
    }

    /// Score `point` and attach a confidence interval derived from
    /// per-tree dispersion. Returns a
    /// [`crate::ScoreWithConfidence`] with `score` (mean), `stddev`
    /// (unbiased sample), `stderr` (`stddev / sqrt(n)`), and
    /// `trees_evaluated` so callers can build arbitrary-level CIs
    /// via [`crate::ScoreWithConfidence::ci`] /
    /// [`crate::ScoreWithConfidence::ci95`].
    ///
    /// Always walks every tree (no early-term) - use this path when
    /// SOC tuning needs the dispersion estimate on the full
    /// ensemble. [`Self::score_early_term`] reports a similar
    /// `stderr` for latency-bounded paths.
    ///
    /// # Errors
    ///
    /// Same as [`score`](Self::score).
    /// Probe-based anomaly score - the "codisp" variant popularised
    /// by `rrcf` and used by AWS's `getAnomalyScore` visitor.
    ///
    /// For each tree: insert the probe, locate the resulting leaf,
    /// walk leaf→root accumulating
    /// `max(sibling.mass / current_subtree.mass)` across ancestors,
    /// then remove the probe. The per-tree codisp is averaged
    /// across the ensemble.
    ///
    /// Trade-off vs [`Self::score`]:
    ///
    /// - Accuracy: probe-based captures *contextual* isolation
    ///   (how much mass would displace if this point were removed)
    ///   and typically scores wider-window contextual anomalies
    ///   better. Matches the scoring semantic of `rrcf` / AWS Java.
    /// - Cost: insert + delete per probe mutates the forest and
    ///   rebuilds ancestor bounding boxes. Roughly 2-5× the latency
    ///   of [`Self::score`] on a single probe. Use for SOC triage
    ///   / forensics; keep [`Self::score`] on the eBPF hot path.
    ///
    /// Mutating the forest means the call takes `&mut self`. Under
    /// `parallel`, the per-tree walks cannot run concurrently on
    /// the same forest - this path is serial by design.
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] on non-finite input.
    /// - [`RcfError::EmptyForest`] when no tree accepted the probe
    ///   (every tree's reservoir rejected it).
    /// - Propagates [`Self::update_indexed`] / [`Self::delete`] failures.
    #[must_use = "detector output should be checked - dropping it silently usually indicates a logic bug"]
    pub fn score_codisp(&mut self, point: &[f64; D]) -> RcfResult<AnomalyScore> {
        self.ensure_finite_metered(point)?;
        let idx = self.update_indexed(*point)?;

        // Per-tree walks are read-only on the tree store once the
        // probe has been inserted. The only mutation is the outer
        // insert/delete around the loop - already serial. Under
        // `parallel` the walks fan out across trees via rayon;
        // per-tree order is irrelevant to the final mean.
        let walk_result = codisp_walk_all_trees(&self.trees, idx);

        // Always delete the probe - even on walk error - to keep
        // the forest clean.
        let _ = self.delete(idx);

        let (total, count) = walk_result?;
        if count == 0 {
            return Err(RcfError::EmptyForest);
        }
        #[allow(clippy::cast_precision_loss)]
        let mean = total / count as f64;
        let score = AnomalyScore::new(mean.max(0.0))?;
        #[cfg(feature = "std")]
        self.metrics
            .observe_histogram(crate::metrics::names::SCORE_OBSERVATION, f64::from(score));
        Ok(score)
    }

    /// Stateless codisp score - descends every tree root → leaf
    /// along `cut.left_of(point)`, accumulates the maximum per-depth
    /// `sibling_mass / subtree_mass` ratio, and averages across the
    /// ensemble.
    ///
    /// **Fix for the mutating codisp drift bug**: [`Self::score_codisp`]
    /// inserts the probe into the reservoir, walks leaf → root,
    /// deletes the probe. The `delete` cannot restore baseline
    /// points the insert evicted, so over a long eval stream the
    /// reservoir drifts away from the frozen warm-phase baseline.
    /// Observed on NAB `rogue_hold`: same seed, same algorithm,
    /// AUC drifts from 0.69 (fresh forest) to 0.20 after ~5 k probes.
    ///
    /// `score_codisp_stateless` takes `&self`, never touches the
    /// reservoir, and parallelises across trees under `parallel` -
    /// same cost profile as [`Self::score`] plus a handful of mass
    /// lookups per depth. Matches the classical "frozen baseline"
    /// semantic AWS Java / rrcf claim but don't enforce.
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] on non-finite input.
    /// - [`RcfError::EmptyForest`] when no tree holds any leaf.
    pub fn score_codisp_stateless(&self, point: &[f64; D]) -> RcfResult<AnomalyScore> {
        self.ensure_finite_metered(point)?;
        let scaled = self.scale_point_copy(point);
        let point = &scaled;

        #[cfg(feature = "parallel")]
        let (total, count) = if let Some(p) = self
            .pool
            .as_deref()
            .filter(|_| codisp_fan_out_pays(self.trees.len()))
        {
            p.install(|| codisp_stateless_aggregate(&self.trees, point))?
        } else {
            codisp_stateless_aggregate(&self.trees, point)?
        };

        #[cfg(not(feature = "parallel"))]
        let (total, count) = codisp_stateless_aggregate(&self.trees, point)?;

        if count == 0 {
            return Err(RcfError::EmptyForest);
        }

        #[allow(clippy::cast_precision_loss)]
        let mean = total / count as f64;
        let score = AnomalyScore::new(mean.max(0.0))?;
        #[cfg(feature = "std")]
        self.metrics
            .observe_histogram(crate::metrics::names::SCORE_OBSERVATION, f64::from(score));
        Ok(score)
    }

    /// Batched stateless codisp - aligns with the frozen-baseline
    /// semantic by construction. Each probe is scored via
    /// [`Self::score_codisp_stateless`] (root → leaf walk, no
    /// reservoir mutation) and rayon fans out across probes on top
    /// of the per-tree parallelism inside each call.
    ///
    /// This is the P2 fix for [`Self::score_codisp_many`]'s
    /// large-batch failure: the mutating batched variant hits
    /// `EmptyForest` on batches larger than `sample_size` because
    /// pre-inserted probes saturate the reservoir. The stateless
    /// batched path has no insertion step, so batch size is only
    /// bounded by memory.
    ///
    /// Semantic: identical to looping [`Self::score_codisp_stateless`]
    /// over the batch. Use this path whenever the caller needs the
    /// codisp signal without mutating the baseline - forensic
    /// replay, SOC triage over a captured window, or any
    /// long-stream evaluation where drift is a concern.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::score_codisp_stateless`] errors.
    pub fn score_codisp_stateless_many(&self, points: &[[f64; D]]) -> RcfResult<Vec<AnomalyScore>> {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let run = || {
                points
                    .par_iter()
                    .map(|p| self.score_codisp_stateless(p))
                    .collect::<RcfResult<Vec<_>>>()
            };
            if let Some(pool) = self.pool.as_deref() {
                pool.install(run)
            } else {
                run()
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            points
                .iter()
                .map(|p| self.score_codisp_stateless(p))
                .collect()
        }
    }

    /// Batched probe-based codisp - amortises the per-probe
    /// insert / delete overhead by pre-inserting all `points` into
    /// every tree, walking leaf → root with a **shared-walk cache**
    /// keyed on leaf [`crate::NodeRef`], then bulk-deleting.
    ///
    /// Expected speedup over a naive loop of [`Self::score_codisp`]:
    ///
    /// - Constant factor from one tree-state mutation per batch per
    ///   tree instead of per probe (cuts reservoir housekeeping
    ///   overhead for SOC forensic replay).
    /// - When probes converge on the same leaf (correlated traffic,
    ///   repeated near-duplicate flows), the leaf-cache collapses
    ///   the leaf → root walk to one `walk_codisp` call per unique
    ///   leaf - the rest are O(1) cache hits.
    ///
    /// # Semantic trade-off
    ///
    /// Probes inserted in the same batch can **see each other** in
    /// the codisp walk (another probe landing as a sibling inflates
    /// that probe's displacement). [`Self::score_codisp`] avoids
    /// this by inserting one probe at a time. When the batch holds
    /// unrelated, uncorrelated probes this is negligible; for
    /// correlated probes the bias can be material. Caller picks the
    /// trade-off: throughput vs purity.
    ///
    /// Batches larger than `sample_size` will saturate every tree's
    /// reservoir and the call returns [`RcfError::EmptyForest`]
    /// (every probe's `leaf_of` misses in at least one tree once
    /// the pre-insert rewrite is complete). Callers that need
    /// frozen-baseline batched codisp on arbitrary-size batches
    /// should prefer [`Self::score_codisp_stateless_many`] - same
    /// semantic, no reservoir mutation, no drift.
    ///
    /// Secondary effect: batched inserts are more likely to evict
    /// reservoir points than one-at-a-time inserts would (a larger
    /// reservoir churn per call). Bulk-delete removes every probe
    /// from storage but cannot restore evicted baseline points -
    /// same eviction semantic as the single-probe path, only more
    /// probes per call.
    ///
    /// Mutates the forest; serial by design (per-tree walk order
    /// cannot run concurrently on the same forest).
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] on any non-finite input in `points`.
    /// - [`RcfError::EmptyForest`] when no tree accepted any probe.
    /// - Propagates [`Self::update_indexed`] / [`Self::delete`] failures.
    #[cfg(feature = "std")]
    pub fn score_codisp_many(&mut self, points: &[[f64; D]]) -> RcfResult<Vec<AnomalyScore>> {
        if points.is_empty() {
            return Ok(Vec::new());
        }
        // Validate input before any tree mutation so an invalid
        // probe does not leave partial state behind.
        for p in points {
            self.ensure_finite_metered(p)?;
        }

        // Pre-insert every probe; record the freshly-assigned idx
        // per (tree-agnostic) point. Aborts mid-batch are possible
        // if `update_indexed` fails - rewind by deleting whatever we
        // already inserted.
        let mut probe_indices: Vec<usize> = Vec::with_capacity(points.len());
        for p in points {
            match self.update_indexed(*p) {
                Ok(idx) => probe_indices.push(idx),
                Err(e) => {
                    for idx in &probe_indices {
                        let _ = self.delete(*idx);
                    }
                    return Err(e);
                }
            }
        }

        let n = points.len();
        // Rayon-parallel per-tree walks. Each worker owns its own
        // leaf-cache `HashMap` so the shared-walk amortisation
        // stays intact, and per-tree `(partial_totals, partial_counts)`
        // `Vec`s are reduced at the end via component-wise sum.
        // Tree state is read-only during the walks (only `walk_codisp`
        // touches `tree.store()`), so `par_iter` over `&self.trees`
        // is sound.
        let per_tree = codisp_many_walks_all_trees(&self.trees, &probe_indices, n);
        let (totals, counts, walk_err) = match per_tree {
            Ok((totals, counts)) => (totals, counts, None),
            Err(e) => (vec![0.0_f64; n], vec![0_usize; n], Some(e)),
        };

        // Always bulk-delete probes - even on walk error - so the
        // forest returns to a clean state before the error surfaces.
        for idx in &probe_indices {
            let _ = self.delete(*idx);
        }

        if let Some(e) = walk_err {
            return Err(e);
        }

        let mut out = Vec::with_capacity(n);
        for (total, count) in totals.into_iter().zip(counts) {
            if count == 0 {
                return Err(RcfError::EmptyForest);
            }
            #[allow(clippy::cast_precision_loss)]
            let mean = total / count as f64;
            let score = AnomalyScore::new(mean.max(0.0))?;
            #[cfg(feature = "std")]
            self.metrics
                .observe_histogram(crate::metrics::names::SCORE_OBSERVATION, f64::from(score));
            out.push(score);
        }
        Ok(out)
    }

    /// Score `point` with per-tree dispersion statistics. Returns
    /// a [`crate::ScoreWithConfidence`] packing the ensemble mean,
    /// sample stddev, stderr, and tree count - use `ci95` /
    /// `ci(z)` for confidence-interval bands.
    ///
    /// # Errors
    ///
    /// Same as [`Self::score`].
    #[must_use = "detector output should be checked - dropping it silently usually indicates a logic bug"]
    pub fn score_with_confidence(
        &self,
        point: &[f64; D],
    ) -> RcfResult<crate::score_ci::ScoreWithConfidence> {
        self.ensure_finite_metered(point)?;
        let scaled = self.scale_point_copy(point);
        let probe: &[f64; D] = &scaled;

        // Collect per-tree scores into a small Vec (≤ num_trees f64s).
        let mut samples: Vec<f64> = Vec::with_capacity(self.trees.len());
        for (tree, _, _) in &self.trees {
            let Some(root) = tree.root() else {
                continue;
            };
            let mass = tree.store().view(root)?.mass();
            let visitor = ScalarScoreVisitor::new(mass);
            let s = tree.traverse(probe, &self.point_store, visitor)?;
            samples.push(f64::from(s));
        }
        if samples.is_empty() {
            return Err(RcfError::EmptyForest);
        }

        let n = samples.len();
        #[allow(clippy::cast_precision_loss)]
        let n_f = n as f64;
        let mean = samples.iter().sum::<f64>() / n_f;
        let variance = if n > 1 {
            let sq: f64 = samples.iter().map(|x| (x - mean).powi(2)).sum();
            #[allow(clippy::cast_precision_loss)]
            {
                sq / (n - 1) as f64
            }
        } else {
            0.0
        };
        let stddev = variance.sqrt();
        let stderr = stddev / n_f.sqrt();
        let score = AnomalyScore::new(mean.max(0.0))?;
        #[cfg(feature = "std")]
        self.metrics
            .observe_histogram(crate::metrics::names::SCORE_OBSERVATION, f64::from(score));
        Ok(crate::score_ci::ScoreWithConfidence {
            score,
            trees_evaluated: n,
            stddev,
            stderr,
        })
    }

    /// Compute the per-feature attribution of `point`'s anomaly
    /// score. Returns the mean [`DiVector`] across all trees that
    /// hold leaves.
    ///
    /// # Errors
    ///
    /// Same as [`score`](Self::score).
    #[must_use = "detector output should be checked - dropping it silently usually indicates a logic bug"]
    pub fn attribution(&self, point: &[f64; D]) -> RcfResult<DiVector> {
        self.ensure_finite_metered(point)?;
        let scaled = self.scale_point_copy(point);
        let point = &scaled;

        #[cfg(feature = "parallel")]
        let (mut accumulator, count) = if let Some(p) = self
            .pool
            .as_deref()
            .filter(|_| fan_out_pays(self.trees.len(), D))
        {
            p.install(|| attribution_aggregate::<D>(&self.trees, &self.point_store, point))?
        } else {
            attribution_aggregate::<D>(&self.trees, &self.point_store, point)?
        };

        #[cfg(not(feature = "parallel"))]
        let (mut accumulator, count) =
            attribution_aggregate::<D>(&self.trees, &self.point_store, point)?;

        if count == 0 {
            return Err(RcfError::EmptyForest);
        }

        #[allow(clippy::cast_precision_loss)]
        let divisor = count as f64;
        accumulator.scale(divisor)?;
        #[cfg(feature = "std")]
        self.metrics
            .inc_counter(crate::metrics::names::ATTRIBUTION_TOTAL, 1);
        Ok(accumulator)
    }

    /// Single-walk score + attribution - when the caller needs both,
    /// this path traverses each tree **once** instead of twice. Saves
    /// the second round of cache loads, bounding-box probability
    /// SIMD passes, and rayon fan-out. Roughly the cost of a lone
    /// [`Self::attribution`] call; the `AnomalyScore` sortie is free.
    ///
    /// Semantically identical to calling [`Self::score`] and
    /// [`Self::attribution`] back-to-back (up to floating-point
    /// summation order).
    ///
    /// # Errors
    ///
    /// Same as [`Self::score`] / [`Self::attribution`].
    #[must_use = "detector output should be checked - dropping it silently usually indicates a logic bug"]
    pub fn score_and_attribution(&self, point: &[f64; D]) -> RcfResult<(AnomalyScore, DiVector)> {
        self.ensure_finite_metered(point)?;
        let scaled = self.scale_point_copy(point);
        let point = &scaled;

        #[cfg(feature = "parallel")]
        let (total, mut accumulator, count) = if let Some(p) = self
            .pool
            .as_deref()
            .filter(|_| fan_out_pays(self.trees.len(), D))
        {
            p.install(|| score_attribution_aggregate::<D>(&self.trees, &self.point_store, point))?
        } else {
            score_attribution_aggregate::<D>(&self.trees, &self.point_store, point)?
        };

        #[cfg(not(feature = "parallel"))]
        let (total, mut accumulator, count) =
            score_attribution_aggregate::<D>(&self.trees, &self.point_store, point)?;

        if count == 0 {
            return Err(RcfError::EmptyForest);
        }

        #[allow(clippy::cast_precision_loss)]
        let divisor = count as f64;
        let mean = total / divisor;
        let score = AnomalyScore::new(mean.max(0.0))?;
        accumulator.scale(divisor)?;

        #[cfg(feature = "std")]
        {
            self.metrics
                .observe_histogram(crate::metrics::names::SCORE_OBSERVATION, f64::from(score));
            self.metrics
                .inc_counter(crate::metrics::names::ATTRIBUTION_TOTAL, 1);
        }
        Ok((score, accumulator))
    }

    /// Bulk-score a slice of points - under the `parallel` feature
    /// each point is fanned out to rayon workers across the batch
    /// while each individual score still parallelises across trees
    /// inside the thread pool. 2-3× speedup over a serial
    /// `for p in points { f.score(p)? }` loop on batched workloads
    /// (SOC forensic replay, offline backfill, periodic scan).
    ///
    /// Returns a `Vec` of scores in the same order as the input
    /// slice. On the first error the whole batch aborts - the
    /// partial result set is dropped to keep the API pure.
    ///
    /// # Errors
    ///
    /// Propagates any [`Self::score`] error hit while processing
    /// the batch.
    #[must_use = "detector output should be checked - dropping it silently usually indicates a logic bug"]
    pub fn score_many(&self, points: &[[f64; D]]) -> RcfResult<Vec<AnomalyScore>> {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let run = || {
                points
                    .par_iter()
                    .map(|p| self.score(p))
                    .collect::<RcfResult<Vec<_>>>()
            };
            if let Some(pool) = self.pool.as_deref() {
                pool.install(run)
            } else {
                run()
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            points.iter().map(|p| self.score(p)).collect()
        }
    }

    /// No-alloc bulk scoring - invoke `on_score(index, score)` for
    /// every probe in order instead of collecting a `Vec`. Avoids
    /// the intermediate allocation on hot paths where the caller
    /// streams results directly into a writer, histogram, or alert
    /// pipeline.
    ///
    /// Runs serially on purpose - the callback is invoked from the
    /// caller's thread in input order, so `Fn(usize, AnomalyScore)`
    /// does not need to be `Send + Sync`. For parallel batch work
    /// where the order / thread-affinity does not matter, keep
    /// using [`Self::score_many`].
    ///
    /// # Errors
    ///
    /// Aborts on the first [`Self::score`] error; earlier callback
    /// invocations are preserved (caller-visible side effects up to
    /// that point are final).
    pub fn score_many_with<F>(&self, points: &[[f64; D]], mut on_score: F) -> RcfResult<()>
    where
        F: FnMut(usize, AnomalyScore),
    {
        for (i, p) in points.iter().enumerate() {
            let s = self.score(p)?;
            on_score(i, s);
        }
        Ok(())
    }

    /// Bulk early-termination scoring - same batch semantics as
    /// [`Self::score_many`] but each point goes through the
    /// sequential-per-tree short-circuit path. Best pick when the
    /// caller expects many points to early-stop (baseline-heavy
    /// batches).
    ///
    /// # Errors
    ///
    /// Propagates any [`Self::score_early_term`] error hit while
    /// processing the batch.
    #[must_use = "detector output should be checked - dropping it silently usually indicates a logic bug"]
    pub fn score_many_early_term(
        &self,
        points: &[[f64; D]],
        config: EarlyTermConfig,
    ) -> RcfResult<Vec<EarlyTermScore>> {
        config.validate()?;
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let run = || {
                points
                    .par_iter()
                    .map(|p| self.score_early_term(p, config))
                    .collect::<RcfResult<Vec<_>>>()
            };
            if let Some(pool) = self.pool.as_deref() {
                pool.install(run)
            } else {
                run()
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            points
                .iter()
                .map(|p| self.score_early_term(p, config))
                .collect()
        }
    }

    /// Bulk per-feature attribution - same batch semantics as
    /// [`Self::score_many`].
    ///
    /// # Errors
    ///
    /// Propagates any [`Self::attribution`] error hit while
    /// processing the batch.
    pub fn attribution_many(&self, points: &[[f64; D]]) -> RcfResult<Vec<DiVector>> {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            let run = || {
                points
                    .par_iter()
                    .map(|p| self.attribution(p))
                    .collect::<RcfResult<Vec<_>>>()
            };
            if let Some(pool) = self.pool.as_deref() {
                pool.install(run)
            } else {
                run()
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            points.iter().map(|p| self.attribution(p)).collect()
        }
    }

    /// Compute an imputation-like forensic baseline for `point`:
    /// per-dim mean / stddev / delta / z-score against every
    /// sample currently held in any tree's reservoir. Returns the
    /// caller-facing result in *raw* point space - the internal
    /// `feature_scales` transform is inverted so SOC dashboards see
    /// the same coordinates they passed in.
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] when `point` contains a non-finite
    ///   component.
    /// - [`RcfError::EmptyForest`] when no tree currently holds a
    ///   live point.
    pub fn forensic_baseline(
        &self,
        point: &[f64; D],
    ) -> RcfResult<crate::forensic::ForensicBaseline<D>> {
        self.ensure_finite_metered(point)?;

        // Bitmap dedup: point_idx is a slot index bounded by
        // `point_store.capacity()`. A flat `Vec<bool>` sized at
        // capacity is cache-friendlier than a `HashSet<usize>` when
        // the same idx appears across multiple reservoirs.
        let capacity = self.point_store.capacity();
        let mut seen = vec![false; capacity];
        let mut unique_count = 0_usize;
        for (_, sampler, _) in &self.trees {
            for idx in sampler.iter_indices() {
                if idx < capacity && !seen[idx] {
                    seen[idx] = true;
                    unique_count = unique_count.saturating_add(1);
                }
            }
        }
        if unique_count == 0 {
            return Err(RcfError::EmptyForest);
        }

        // Welford aggregate in *scaled* space (stored points are
        // already scaled).
        let mut n = 0_usize;
        let mut mean_scaled = [0.0_f64; D];
        let mut m2 = [0.0_f64; D];
        for (idx, hit) in seen.iter().enumerate() {
            if !*hit {
                continue;
            }
            let Some(p_scaled) = self.point_store.point(idx) else {
                continue;
            };
            n = n.saturating_add(1);
            #[allow(clippy::cast_precision_loss)]
            let n_f = n as f64;
            for d in 0..D {
                let delta = p_scaled[d] - mean_scaled[d];
                mean_scaled[d] += delta / n_f;
                let delta2 = p_scaled[d] - mean_scaled[d];
                m2[d] += delta * delta2;
            }
        }
        if n == 0 {
            return Err(RcfError::EmptyForest);
        }

        // Unscale mean / stddev back to raw coordinates.
        let scales: Option<&Vec<f64>> = self.config.feature_scales.as_ref();
        let mut expected = [0.0_f64; D];
        let mut stddev = [0.0_f64; D];
        for d in 0..D {
            let scale_d = scales
                .and_then(|v| v.get(d).copied())
                .filter(|s| s.abs() > f64::EPSILON)
                .unwrap_or(1.0);
            expected[d] = mean_scaled[d] / scale_d;
            #[allow(clippy::cast_precision_loss)]
            let variance_scaled = if n >= 2 { m2[d] / (n - 1) as f64 } else { 0.0 };
            stddev[d] = variance_scaled.sqrt() / scale_d.abs();
        }

        let observed = *point;
        let mut delta_arr = [0.0_f64; D];
        let mut zscore = [0.0_f64; D];
        for d in 0..D {
            delta_arr[d] = observed[d] - expected[d];
            zscore[d] = if stddev[d] > 0.0 {
                delta_arr[d] / stddev[d]
            } else {
                0.0
            };
        }
        Ok(crate::forensic::ForensicBaseline {
            observed,
            expected,
            stddev,
            delta: delta_arr,
            zscore,
            live_points: n,
        })
    }
}
