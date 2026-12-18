//! Adaptive-threshold wrapper around [`RandomCutForest`].
//!
//! [`ThresholdedForest`] composes a [`RandomCutForest`] with an EMA of
//! the anomaly-score stream ([`EmaStats`]) and derives a continuously
//! updated threshold:
//!
//! ```text
//! threshold  = max(min_threshold, mean + z_factor · stddev)
//! is_anomaly = ready && score > threshold
//! grade      = clamp01( (score − threshold) / (z_factor · stddev) )  if ready
//!            | 0.0                                                   otherwise
//! ```
//!
//! where `ready` means the detector has seen at least
//! `min_observations` points *and* the running stddev is strictly
//! positive. The `ready` flag guards the cold-start period so callers
//! never see spurious anomaly verdicts on the first few points (the
//! EMA has not yet converged and the bootstrap variance is exactly
//! zero).
//!
//! # Scoring protocol
//!
//! `process(point)` evaluates the point *before* inserting it into
//! the forest. This avoids a self-referential bias where the freshly
//! inserted point would be scored against a forest that already
//! contains it - always shallow, always low-anomaly. The stats EMA
//! is updated with the pre-insert score so the threshold adapts to
//! the distribution of scores the forest would assign to unseen
//! points.
//!
//! # Learning policy
//!
//! By default every processed point is then inserted into the forest
//! and its score folded into the statistics. Under
//! [`AnomalyLearning::Withhold`] a point graded anomalous is scored
//! and graded but left out of **both** the forest and the score
//! statistics, for at most `max_consecutive` anomalous points in a
//! row. Leaving it out of the statistics is what keeps the policy
//! coherent: were the scores of a withheld run still recorded, the
//! threshold would climb until the run stopped grading anomalous and
//! the forest started learning it, which is the outcome the policy
//! exists to prevent. Once the run is exhausted the points are learned
//! and recorded like any other, so a lasting regime change is
//! absorbed; the first non-anomalous point ends the run.
//!
//! The cost is that the statistics then describe a score distribution
//! with its upper tail cut at the threshold, isolated false positives
//! included. The threshold therefore sits lower than under
//! [`AnomalyLearning::Always`] and the steady-state alert rate is
//! higher. Under `ZSigma` the decayed statistics settle on a fixed
//! point; under `Quantile` the digest never forgets, so the threshold
//! keeps drifting down, slowly, as the stream lengthens.

use alloc::vec::Vec;

use crate::config::RcfConfig;
use crate::domain::point::ensure_finite;
use crate::domain::{AnomalyScore, DiVector};
use crate::error::{RcfError, RcfResult};
use crate::forest::RandomCutForest;
use crate::thresholded::config::{AnomalyLearning, ThresholdMode, ThresholdedConfig};
use crate::thresholded::grade::AnomalyGrade;
use crate::thresholded::stats::EmaStats;

/// Adaptive-threshold detector composed of a [`RandomCutForest`] plus
/// a running EMA of the anomaly-score stream.
///
/// Instantiate via [`crate::ThresholdedForestBuilder`]. The type
/// parameter `D` is the per-point dimensionality, pinned at compile
/// time exactly like the bare [`RandomCutForest`].
///
/// # Examples
///
/// ```
/// use anomstream_core::ThresholdedForestBuilder;
///
/// let mut detector = ThresholdedForestBuilder::<2>::new()
///     .num_trees(50)
///     .sample_size(64)
///     .min_observations(4)
///     .seed(42)
///     .build()
///     .unwrap();
/// for i in 0..64 {
///     let v = f64::from(i) * 0.01;
///     let _ = detector.process([v, v + 0.5]).unwrap();
/// }
/// let verdict = detector.process([10.0, 10.0]).unwrap();
/// assert!(verdict.ready());
/// ```
#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ThresholdedForest<const D: usize> {
    /// Underlying random cut forest.
    forest: RandomCutForest<D>,
    /// Threshold-layer configuration.
    thresholded: ThresholdedConfig,
    /// Running mean/variance of the per-point anomaly scores.
    stats: EmaStats,
    /// Streaming quantile estimator over the score stream. Only
    /// consulted when `thresholded.threshold_mode` is
    /// [`crate::thresholded::ThresholdMode::Quantile`]. Kept
    /// populated under both modes so mode swaps at runtime (not
    /// supported today, but persistence migrations tomorrow) do
    /// not start from a cold digest.
    tdigest: crate::TDigest,
    /// Length of the current run of consecutive anomalous points kept
    /// out of the forest under [`AnomalyLearning::Withhold`]. Capped
    /// at the policy's `max_consecutive`; zero outside a run and
    /// under [`AnomalyLearning::Always`]. Part of the snapshot, so a
    /// restored detector resumes the run where it stopped.
    withheld_run: u32,
    /// Observability sink for threshold-layer events. Distinct from
    /// the inner forest's sink so wrapper-only metrics
    /// (`rcf_process_total`, `rcf_anomalies_fired_total`,
    /// `rcf_threshold_current`, `rcf_grade`) do not duplicate the
    /// forest's counters.
    #[cfg(feature = "std")]
    #[cfg_attr(
        feature = "serde",
        serde(skip, default = "crate::metrics::default_sink")
    )]
    metrics: std::sync::Arc<dyn crate::metrics::MetricsSink>,
}

impl<const D: usize> ThresholdedForest<D> {
    /// Low-level constructor used by [`crate::ThresholdedForestBuilder::build`].
    ///
    /// Both `forest` and `thresholded` are expected to have been
    /// validated upstream; this function only wires them together and
    /// constructs the EMA.
    ///
    /// # Errors
    ///
    /// Propagates [`EmaStats::new`] failures (non-finite decay etc.).
    pub fn from_parts(
        forest: RandomCutForest<D>,
        thresholded: ThresholdedConfig,
    ) -> RcfResult<Self> {
        thresholded.validate()?;
        let stats = EmaStats::new(thresholded.score_decay)?;
        let tdigest = crate::TDigest::with_default_compression();
        Ok(Self {
            forest,
            thresholded,
            stats,
            tdigest,
            withheld_run: 0,
            #[cfg(feature = "std")]
            metrics: crate::metrics::default_sink(),
        })
    }

    /// Install a [`crate::MetricsSink`] - every subsequent
    /// `process` / `score_only` call emits counters and histograms
    /// into it. Does **not** propagate to the underlying forest;
    /// install on the forest separately if you also want low-level
    /// `rcf_updates_total` / `rcf_score` / `rcf_deletes_total`
    /// events.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn with_metrics_sink(
        mut self,
        sink: std::sync::Arc<dyn crate::metrics::MetricsSink>,
    ) -> Self {
        self.metrics = sink;
        self
    }

    /// Read-only handle to the installed threshold-layer sink.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn metrics_sink(&self) -> &std::sync::Arc<dyn crate::metrics::MetricsSink> {
        &self.metrics
    }

    /// Read-only access to the underlying forest.
    #[must_use]
    pub fn forest(&self) -> &RandomCutForest<D> {
        &self.forest
    }

    /// Read-only access to the forest configuration.
    #[must_use]
    pub fn forest_config(&self) -> &RcfConfig {
        self.forest.config()
    }

    /// Threshold-layer configuration.
    #[must_use]
    pub fn thresholded_config(&self) -> &ThresholdedConfig {
        &self.thresholded
    }

    /// Running statistics of the anomaly-score stream.
    #[must_use]
    pub fn stats(&self) -> &EmaStats {
        &self.stats
    }

    /// Number of consecutive anomalous points currently kept out of
    /// the forest by [`AnomalyLearning::Withhold`]. Reaches the
    /// policy's `max_consecutive` when the run is exhausted and the
    /// detector has started learning it; back to zero on the first
    /// non-anomalous point. Always zero under
    /// [`AnomalyLearning::Always`].
    #[must_use]
    pub fn withheld_run(&self) -> u32 {
        self.withheld_run
    }

    /// Current adaptive threshold. Clamped to the configured floor
    /// whenever the detector has not yet accumulated enough
    /// observations to trust the running statistic (stddev under
    /// `ZSigma`, quantile under `Quantile`).
    #[must_use]
    pub fn current_threshold(&self) -> f64 {
        self.threshold_and_span()
            .map_or(self.thresholded.min_threshold, |(threshold, _)| threshold)
    }

    /// Adaptive threshold currently in effect, paired with the score
    /// distance above it that grades `1.0`. `None` while the detector
    /// is not ready: fewer than `min_observations` scores recorded, a
    /// zero stddev under `ZSigma`, or an empty digest under
    /// `Quantile`.
    ///
    /// Reads the digest through a shared borrow, which is exact
    /// because [`Self::record_score`] flushes it after every score in
    /// `Quantile` mode.
    fn threshold_and_span(&self) -> Option<(f64, f64)> {
        if self.stats.observations() < self.thresholded.min_observations {
            return None;
        }
        let floor = self.thresholded.min_threshold;
        match self.thresholded.threshold_mode {
            ThresholdMode::ZSigma { z_factor } => {
                let stddev = self.stats.stddev();
                if stddev <= 0.0 {
                    return None;
                }
                let adaptive = self.stats.mean() + z_factor * stddev;
                Some((adaptive.max(floor), z_factor * stddev))
            }
            ThresholdMode::Quantile { p } => {
                let threshold = self.tdigest.quantile_flushed(p)?.max(floor);
                // Grade span: distance from `p` to `max` on the
                // empirical distribution. Heavy-tail-aware: a score
                // at the observed maximum grades 1.0 whatever the
                // absolute magnitude.
                let max = self.tdigest.max().unwrap_or(threshold);
                Some((threshold, (max - threshold).max(f64::EPSILON)))
            }
        }
    }

    /// Score `point` against the *current* forest and grade it against
    /// the adaptive threshold, then, unless the configured
    /// [`AnomalyLearning`] policy withholds it, insert it into the
    /// forest and fold its score into the running statistics.
    ///
    /// The first call returns a warming-up verdict (`ready = false`,
    /// `is_anomaly = false`) because the forest holds no leaves yet.
    /// Subsequent calls within the `min_observations` warmup window
    /// also return `ready = false`. Warm-up points are always learned.
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] when the point contains a non-finite
    ///   component.
    /// - Any error bubbled up from [`RandomCutForest::update`] or
    ///   [`RandomCutForest::score`].
    #[must_use = "detector output should be checked - dropping it silently usually indicates a logic bug"]
    pub fn process(&mut self, point: [f64; D]) -> RcfResult<AnomalyGrade> {
        let (_, verdict) = self.process_indexed(point)?;
        Ok(verdict)
    }

    /// Score `point` and grade it without touching the forest or the
    /// running statistics. Useful for re-evaluating a point against a
    /// snapshot of the model without contaminating the training
    /// stream.
    ///
    /// On an empty forest (no points have been inserted yet), returns
    /// a warming-up verdict (`ready = false`, `is_anomaly = false`)
    /// rather than an error - mirrors [`Self::process`]'s cold-start
    /// handling so callers can query the detector during the warmup
    /// window without special-casing the empty case.
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] when the point contains a non-finite
    ///   component.
    /// - Any other error bubbled up from [`RandomCutForest::score`].
    pub fn score_only(&self, point: &[f64; D]) -> RcfResult<AnomalyGrade> {
        match self.forest.score(point) {
            Ok(score) => self.grade_from_score(score),
            Err(RcfError::EmptyForest) => AnomalyGrade::new(
                AnomalyScore::new(0.0)?,
                self.thresholded.min_threshold,
                0.0,
                false,
                false,
            ),
            Err(other) => Err(other),
        }
    }

    /// Compute the per-feature attribution of `point`'s anomaly score
    /// against the underlying forest. Forwarded to
    /// [`RandomCutForest::attribution`]; the threshold layer has no
    /// bearing on attribution.
    ///
    /// # Errors
    ///
    /// Same as [`RandomCutForest::attribution`].
    pub fn attribution(&self, point: &[f64; D]) -> RcfResult<DiVector> {
        self.forest.attribution(point)
    }

    /// Bulk-score a batch of points without touching the threshold
    /// layer's stats. Returns [`AnomalyGrade`]s graded against the
    /// current adaptive threshold - identical to what
    /// [`Self::score_only`] would emit per point, but parallelised
    /// across the batch via rayon when the `parallel` feature is
    /// enabled.
    ///
    /// # Errors
    ///
    /// Propagates any [`Self::score_only`] error hit while
    /// processing the batch.
    pub fn score_only_many(&self, points: &[[f64; D]]) -> RcfResult<Vec<AnomalyGrade>> {
        #[cfg(feature = "parallel")]
        {
            use rayon::prelude::*;
            points
                .par_iter()
                .map(|p| self.score_only(p))
                .collect::<RcfResult<Vec<_>>>()
        }
        #[cfg(not(feature = "parallel"))]
        {
            points.iter().map(|p| self.score_only(p)).collect()
        }
    }

    /// Bulk per-feature attribution. Delegates to
    /// [`RandomCutForest::attribution_many`].
    ///
    /// # Errors
    ///
    /// Same as [`RandomCutForest::attribution_many`].
    pub fn attribution_many(&self, points: &[[f64; D]]) -> RcfResult<Vec<DiVector>> {
        self.forest.attribution_many(points)
    }

    /// Imputation-like forensic baseline. Delegates to
    /// [`RandomCutForest::forensic_baseline`].
    ///
    /// # Errors
    ///
    /// Same as [`RandomCutForest::forensic_baseline`].
    pub fn forensic_baseline(
        &self,
        point: &[f64; D],
    ) -> RcfResult<crate::forensic::ForensicBaseline<D>> {
        self.forest.forensic_baseline(point)
    }

    /// Bulk early-termination scoring. Delegates to
    /// [`RandomCutForest::score_many_early_term`] - the threshold
    /// layer does not alter the scoring path.
    ///
    /// # Errors
    ///
    /// Same as [`RandomCutForest::score_many_early_term`].
    pub fn score_many_early_term(
        &self,
        points: &[[f64; D]],
        config: crate::early_term::EarlyTermConfig,
    ) -> RcfResult<Vec<crate::early_term::EarlyTermScore>> {
        self.forest.score_many_early_term(points, config)
    }

    /// Early-termination variant of the scoring path - delegates to
    /// [`RandomCutForest::score_early_term`]. Does not update the
    /// thresholded layer's stats (this is a read path, not a
    /// training path).
    ///
    /// # Errors
    ///
    /// Same as [`RandomCutForest::score_early_term`].
    pub fn score_early_term(
        &self,
        point: &[f64; D],
        config: crate::early_term::EarlyTermConfig,
    ) -> RcfResult<crate::early_term::EarlyTermScore> {
        self.forest.score_early_term(point, config)
    }

    /// Drop every statistic and warm-up sample. The underlying forest
    /// is left untouched - callers who want a full reset should
    /// rebuild via the builder. Used by tests and by callers that
    /// want to re-enter a warmup phase after a major regime change.
    /// Also ends any run of withheld anomalous points.
    pub fn reset_stats(&mut self) {
        self.stats.reset();
        self.tdigest.reset();
        self.withheld_run = 0;
    }

    /// Retract a previously-observed point from the underlying forest
    /// by its `point_idx`. Delegates to
    /// [`RandomCutForest::delete`] - the threshold layer's stats are
    /// left untouched (they already reflect the score that was
    /// emitted when the point was processed).
    ///
    /// # Errors
    ///
    /// Same as [`RandomCutForest::delete`].
    pub fn delete(&mut self, point_idx: usize) -> RcfResult<bool> {
        self.forest.delete(point_idx)
    }

    /// Retract every point whose stored value bit-matches `point`.
    /// Delegates to [`RandomCutForest::delete_by_value`].
    ///
    /// # Errors
    ///
    /// Same as [`RandomCutForest::delete_by_value`].
    pub fn delete_by_value(&mut self, point: &[f64; D]) -> RcfResult<usize> {
        self.forest.delete_by_value(point)
    }

    /// Same as [`Self::process`] but also returns the `point_idx` the
    /// underlying forest assigned to the observation, paired with the
    /// usual graded verdict. Callers that want to later retract the
    /// observation via [`Self::delete`] should store the index from
    /// this call.
    ///
    /// The index is `None` when the point was not inserted: under
    /// [`AnomalyLearning::Withhold`], an anomalous point inside the
    /// withheld run has no slot in the forest and nothing to retract.
    /// Under [`AnomalyLearning::Always`] it is always `Some`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::process`].
    pub fn process_indexed(&mut self, point: [f64; D]) -> RcfResult<(Option<usize>, AnomalyGrade)> {
        ensure_finite(&point)?;

        // Score against the forest BEFORE the insert - a post-insert
        // score would bias the result toward "seen" for the freshly
        // inserted point and distort the threshold-driving statistics.
        let score = match self.forest.score(&point) {
            Ok(s) => s,
            Err(RcfError::EmptyForest) => {
                // Cold start: no leaves yet. Record the insert,
                // emit a warming-up verdict, do not update stats.
                let idx = self.forest.update_indexed(point)?;
                let verdict = AnomalyGrade::new(
                    AnomalyScore::new(0.0)?,
                    self.thresholded.min_threshold,
                    0.0,
                    false,
                    false,
                )?;
                #[cfg(feature = "std")]
                self.emit_process_metrics(&verdict);
                return Ok((Some(idx), verdict));
            }
            Err(other) => return Err(other),
        };

        let verdict = self.grade_from_score(score)?;
        let idx = if self.admits(verdict.is_anomaly()) {
            let idx = self.forest.update_indexed(point)?;
            self.record_score(f64::from(score));
            Some(idx)
        } else {
            None
        };
        #[cfg(feature = "std")]
        self.emit_process_metrics(&verdict);
        Ok((idx, verdict))
    }

    /// Apply the [`AnomalyLearning`] policy to a point whose verdict
    /// is `anomalous` and advance the withheld-run counter. Returns
    /// whether the point is to be learned.
    fn admits(&mut self, anomalous: bool) -> bool {
        match self.thresholded.anomaly_learning {
            AnomalyLearning::Always => true,
            AnomalyLearning::Withhold { max_consecutive } => {
                if !anomalous {
                    self.withheld_run = 0;
                    true
                } else if self.withheld_run < max_consecutive {
                    self.withheld_run += 1;
                    false
                } else {
                    true
                }
            }
        }
    }

    /// Timestamped variant of [`Self::process`] - tags the freshly
    /// inserted point with `timestamp` so callers can later prune
    /// history via [`RandomCutForest::delete_before`]. Returns the
    /// same graded verdict as [`Self::process`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::process`].
    pub fn process_at(&mut self, point: [f64; D], timestamp: u64) -> RcfResult<AnomalyGrade> {
        let (_, verdict) = self.process_indexed_at(point, timestamp)?;
        Ok(verdict)
    }

    /// Timestamped variant of [`Self::process_indexed`] - records
    /// the caller-supplied `timestamp` against the fresh `point_idx`.
    /// A withheld point has no index and carries no timestamp.
    ///
    /// # Errors
    ///
    /// Same as [`Self::process_indexed`].
    pub fn process_indexed_at(
        &mut self,
        point: [f64; D],
        timestamp: u64,
    ) -> RcfResult<(Option<usize>, AnomalyGrade)> {
        let (idx, verdict) = self.process_indexed(point)?;
        // Tag only an index the store still holds: a point every
        // reservoir rejected was dropped again by the insert.
        if let Some(idx) = idx
            && self.forest.point_store().ref_count(idx) > 0
        {
            self.forest.set_point_timestamp(idx, timestamp);
        }
        Ok((idx, verdict))
    }

    /// Retract every point whose timestamp is strictly less than
    /// `cutoff`. Forwards to [`RandomCutForest::delete_before`].
    ///
    /// # Errors
    ///
    /// Propagates [`RandomCutForest::delete_before`] failures.
    pub fn delete_before(&mut self, cutoff: u64) -> RcfResult<usize> {
        self.forest.delete_before(cutoff)
    }

    /// Emit the counters / gauges / histograms associated with a
    /// completed `process` call. Called once per public process
    /// entry so cold-start warming-up verdicts are counted too.
    #[cfg(feature = "std")]
    fn emit_process_metrics(&self, verdict: &AnomalyGrade) {
        use crate::metrics::names;
        self.metrics.inc_counter(names::PROCESS_TOTAL, 1);
        self.metrics
            .observe_histogram(names::GRADE_OBSERVATION, verdict.grade());
        if verdict.is_anomaly() {
            self.metrics.inc_counter(names::ANOMALIES_FIRED_TOTAL, 1);
        }
        // The threshold this call graded against, not a second
        // derivation of it.
        self.metrics
            .set_gauge(names::THRESHOLD_CURRENT, verdict.threshold());
        self.metrics.set_gauge(names::EMA_MEAN, self.stats.mean());
        self.metrics
            .set_gauge(names::EMA_STDDEV, self.stats.stddev());
        #[allow(clippy::cast_precision_loss)]
        self.metrics
            .set_gauge(names::OBSERVATIONS_SEEN, self.stats.observations() as f64);
    }

    /// Translate a raw anomaly score into a graded verdict using the
    /// current running statistics. Handles both
    /// [`crate::thresholded::ThresholdMode`] variants.
    fn grade_from_score(&self, score: AnomalyScore) -> RcfResult<AnomalyGrade> {
        let Some((threshold, span)) = self.threshold_and_span() else {
            return AnomalyGrade::new(score, self.thresholded.min_threshold, 0.0, false, false);
        };

        let raw = f64::from(score);
        if raw <= threshold {
            return AnomalyGrade::new(score, threshold, 0.0, false, true);
        }

        let grade = if span > 0.0 {
            ((raw - threshold) / span).clamp(0.0, 1.0)
        } else {
            1.0
        };
        AnomalyGrade::new(score, threshold, grade, true, true)
    }

    /// Fold `score` into both the EMA (always) and the `TDigest`
    /// (always - a mode swap should see a populated digest). Kept
    /// private: every entry point that learns a point routes its
    /// score through here.
    ///
    /// In `Quantile` mode the digest is flushed straight away, so the
    /// threshold can be read through `&self` without missing a score.
    /// Under `ZSigma` the digest is never queried and keeps its own
    /// batched flushes.
    fn record_score(&mut self, raw: f64) {
        self.stats.update(raw);
        self.tdigest.record(raw);
        if matches!(
            self.thresholded.threshold_mode,
            ThresholdMode::Quantile { .. }
        ) {
            self.tdigest.flush();
        }
    }
}

impl<const D: usize> crate::forest::ForestSnapshot for ThresholdedForest<D> {
    fn snapshot_num_trees(&self) -> usize {
        self.forest.num_trees()
    }
    fn snapshot_sample_size(&self) -> usize {
        self.forest.sample_size()
    }
    fn snapshot_dimension(&self) -> usize {
        self.forest.dimension()
    }
    fn snapshot_live_points(&self) -> usize {
        self.forest.point_store().live_count()
    }
    fn snapshot_updates_seen(&self) -> u64 {
        self.forest.updates_seen()
    }
    fn snapshot_memory_estimate(&self) -> usize {
        self.forest.memory_estimate()
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // Tests assert bounds on closed-form quantities.
mod tests {
    use super::*;
    use crate::thresholded::config::ThresholdedForestBuilder;

    fn detector<const D: usize>(min_obs: u64) -> ThresholdedForest<D> {
        ThresholdedForestBuilder::<D>::new()
            .num_trees(50)
            .sample_size(64)
            .min_observations(min_obs)
            .min_threshold(0.0)
            .seed(42)
            .build()
            .unwrap()
    }

    /// Far outside the `[0, 0.1)` box [`trained`] draws its baseline
    /// from.
    const OUTLIER: [f64; 4] = [50.0, 50.0, 50.0, 50.0];

    fn baseline_point(rng: &mut rand_chacha::ChaCha8Rng) -> [f64; 4] {
        use rand::RngExt;
        core::array::from_fn(|_| rng.random::<f64>() * 0.1)
    }

    /// A detector warmed on 512 baseline points and left outside any
    /// withheld run, with the generator that keeps producing its
    /// baseline.
    fn trained(policy: AnomalyLearning) -> (ThresholdedForest<4>, rand_chacha::ChaCha8Rng) {
        use rand::SeedableRng;
        let mut d = ThresholdedForestBuilder::<4>::new()
            .num_trees(100)
            .sample_size(128)
            .min_observations(32)
            .min_threshold(0.1)
            .anomaly_learning(policy)
            .seed(3)
            .build()
            .unwrap();
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        for _ in 0..512 {
            d.process(baseline_point(&mut rng)).unwrap();
        }
        settle(&mut d, &mut rng);
        (d, rng)
    }

    /// Feed baseline points until one is not graded anomalous, which
    /// ends any withheld run.
    fn settle(d: &mut ThresholdedForest<4>, rng: &mut rand_chacha::ChaCha8Rng) {
        for _ in 0..256 {
            if !d.process(baseline_point(rng)).unwrap().is_anomaly() {
                return;
            }
        }
        panic!("the baseline never stopped grading anomalous");
    }

    #[test]
    fn withhold_keeps_an_anomalous_run_out_of_forest_and_statistics() {
        let (mut d, mut rng) = trained(AnomalyLearning::Withhold { max_consecutive: 3 });
        assert_eq!(d.withheld_run(), 0);
        let updates = d.forest().updates_seen();
        let observations = d.stats().observations();
        let threshold = d.current_threshold();

        for run in 1..=3_u32 {
            let (idx, verdict) = d.process_indexed(OUTLIER).unwrap();
            assert!(verdict.is_anomaly(), "outlier {run} did not fire");
            assert_eq!(idx, None);
            assert_eq!(d.withheld_run(), run);
        }
        assert_eq!(d.forest().updates_seen(), updates);
        assert_eq!(d.stats().observations(), observations);
        assert_eq!(d.current_threshold().to_bits(), threshold.to_bits());

        // The run is exhausted: the next anomalous point is learned
        // and its score recorded.
        let (idx, verdict) = d.process_indexed(OUTLIER).unwrap();
        assert!(verdict.is_anomaly());
        assert!(idx.is_some());
        assert_eq!(d.withheld_run(), 3);
        assert_eq!(d.forest().updates_seen(), updates + 1);
        assert_eq!(d.stats().observations(), observations + 1);

        // The first non-anomalous point ends the run.
        settle(&mut d, &mut rng);
        assert_eq!(d.withheld_run(), 0);
    }

    #[test]
    fn always_learns_an_anomalous_point() {
        let (mut d, _) = trained(AnomalyLearning::Always);
        let updates = d.forest().updates_seen();
        let observations = d.stats().observations();
        let (idx, verdict) = d.process_indexed(OUTLIER).unwrap();
        assert!(verdict.is_anomaly());
        assert!(idx.is_some());
        assert_eq!(d.withheld_run(), 0);
        assert_eq!(d.forest().updates_seen(), updates + 1);
        assert_eq!(d.stats().observations(), observations + 1);
    }

    #[test]
    fn withhold_learns_every_warm_up_point() {
        let mut d = ThresholdedForestBuilder::<2>::new()
            .num_trees(50)
            .sample_size(64)
            .min_observations(64)
            .min_threshold(0.0)
            .anomaly_learning(AnomalyLearning::Withhold { max_consecutive: 1 })
            .seed(42)
            .build()
            .unwrap();
        // One cold-start insert, then 64 scored points to reach
        // `min_observations`: none can be graded anomalous, however
        // far apart they sit.
        for i in 0..65_u32 {
            let v = f64::from(i) * 1_000.0;
            let (idx, verdict) = d.process_indexed([v, -v]).unwrap();
            assert!(!verdict.ready());
            assert!(idx.is_some(), "warm-up point {i} was withheld");
        }
        assert_eq!(d.forest().updates_seen(), 65);
        assert_eq!(d.withheld_run(), 0);
    }

    #[test]
    fn a_withheld_point_carries_no_timestamp() {
        let (mut d, _) = trained(AnomalyLearning::Withhold { max_consecutive: 4 });
        let tracked = d.forest().tracked_timestamps();
        let (idx, verdict) = d.process_indexed_at(OUTLIER, 99).unwrap();
        assert!(verdict.is_anomaly());
        assert_eq!(idx, None);
        assert_eq!(d.forest().tracked_timestamps(), tracked);
    }

    #[test]
    fn reset_stats_ends_a_withheld_run() {
        let (mut d, _) = trained(AnomalyLearning::Withhold { max_consecutive: 8 });
        let _ = d.process(OUTLIER).unwrap();
        assert_eq!(d.withheld_run(), 1);
        d.reset_stats();
        assert_eq!(d.withheld_run(), 0);
    }

    #[test]
    fn quantile_threshold_reads_every_recorded_score() {
        use rand::{RngExt, SeedableRng};
        let mut d = ThresholdedForestBuilder::<2>::new()
            .num_trees(50)
            .sample_size(64)
            .min_observations(16)
            .min_threshold(0.0)
            .quantile_threshold(0.95)
            .seed(19)
            .build()
            .unwrap();
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(29);
        // Far fewer scores than the digest buffers before it flushes
        // on its own: the threshold must already see them all.
        for _ in 0..64 {
            let a: f64 = rng.random();
            let b: f64 = rng.random();
            d.process([a, b]).unwrap();
        }
        let mut digest = d.tdigest.clone();
        let expected = digest.quantile(0.95).unwrap();
        assert_eq!(d.current_threshold().to_bits(), expected.max(0.0).to_bits());
    }

    #[test]
    fn cold_start_emits_warming_up_verdict() {
        let mut d = detector::<2>(8);
        let v = d.process([0.1, 0.2]).unwrap();
        assert!(!v.ready());
        assert!(!v.is_anomaly());
        assert_eq!(v.grade(), 0.0);
    }

    #[test]
    fn warmup_period_always_not_ready() {
        let mut d = detector::<2>(32);
        for i in 0..20 {
            let v = f64::from(i) * 0.01;
            let verdict = d.process([v, v + 0.5]).unwrap();
            assert!(!verdict.ready(), "should still be warming up at i={i}");
        }
    }

    #[test]
    fn becomes_ready_after_min_observations() {
        let mut d = detector::<2>(8);
        for i in 0..64 {
            let v = f64::from(i) * 0.01;
            d.process([v, v + 0.5]).unwrap();
        }
        // Probe an existing-ish point; observations > min_obs and
        // stddev should be > 0 after 64 updates.
        let verdict = d.process([0.64, 1.14]).unwrap();
        assert!(verdict.ready());
    }

    #[test]
    fn rejects_non_finite_point() {
        let mut d = detector::<2>(8);
        assert!(matches!(
            d.process([f64::NAN, 0.0]).unwrap_err(),
            RcfError::NaNValue
        ));
    }

    #[test]
    fn score_only_does_not_mutate_stats() {
        let mut d = detector::<2>(4);
        for i in 0..32 {
            let v = f64::from(i) * 0.01;
            d.process([v, v + 0.5]).unwrap();
        }
        let obs_before = d.stats().observations();
        let _ = d.score_only(&[10.0, 10.0]).unwrap();
        assert_eq!(d.stats().observations(), obs_before);
    }

    #[test]
    fn outlier_grades_above_cluster_member() {
        let mut d = detector::<2>(8);
        for i in 0..128 {
            let v = f64::from(i) * 0.01;
            d.process([v, v + 0.5]).unwrap();
        }
        let cluster = d.score_only(&[0.3, 0.8]).unwrap();
        let outlier = d.score_only(&[20.0, 20.0]).unwrap();
        assert!(f64::from(outlier.score()) > f64::from(cluster.score()));
    }

    #[test]
    fn current_threshold_respects_min_floor_during_warmup() {
        let d = detector::<2>(16);
        assert_eq!(d.current_threshold(), 0.0);
    }

    #[test]
    fn quantile_threshold_mode_fires_on_tail_spike() {
        use rand::{RngExt, SeedableRng};
        let mut d = ThresholdedForestBuilder::<2>::new()
            .num_trees(50)
            .sample_size(64)
            .min_observations(16)
            .min_threshold(0.01)
            .quantile_threshold(0.95)
            .seed(19)
            .build()
            .unwrap();
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(29);
        // Warm on in-distribution points.
        for _ in 0..512 {
            let a: f64 = rng.random();
            let b: f64 = rng.random();
            d.process([a, b]).unwrap();
        }
        let warm_threshold = d.current_threshold();
        assert!(warm_threshold > 0.01, "threshold should lift off the floor");
        // A heavy outlier should score above the p95 of the warm
        // distribution → verdict flags `is_anomaly`.
        let outlier = d.process([100.0, -100.0]).unwrap();
        assert!(outlier.ready());
        assert!(outlier.is_anomaly());
    }

    #[test]
    fn quantile_threshold_rejects_invalid_p() {
        let err = ThresholdedForestBuilder::<2>::new()
            .num_trees(50)
            .sample_size(64)
            .quantile_threshold(1.5) // out of (0, 1)
            .build()
            .unwrap_err();
        assert!(matches!(err, RcfError::InvalidConfig(_)));
    }

    #[test]
    fn current_threshold_above_floor_when_stddev_positive() {
        use rand::{RngExt, SeedableRng};
        // Use a non-zero min_threshold and confirm the adaptive
        // threshold rises above it once stats converge.
        let mut d = ThresholdedForestBuilder::<2>::new()
            .num_trees(50)
            .sample_size(64)
            .min_observations(8)
            .min_threshold(0.01)
            .seed(3)
            .build()
            .unwrap();
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(17);
        for _ in 0..256 {
            let a: f64 = rng.random();
            let b: f64 = rng.random();
            d.process([a, b]).unwrap();
        }
        assert!(d.current_threshold() >= 0.01);
    }

    #[test]
    fn attribution_forwards_to_forest() {
        let mut d = detector::<2>(4);
        for i in 0..32 {
            let v = f64::from(i) * 0.01;
            d.process([v, v + 0.5]).unwrap();
        }
        let di = d.attribution(&[10.0, 10.0]).unwrap();
        assert_eq!(di.dim(), 2);
    }

    #[test]
    fn reset_stats_sends_detector_back_to_warmup() {
        let mut d = detector::<2>(4);
        for i in 0..32 {
            let v = f64::from(i) * 0.01;
            d.process([v, v + 0.5]).unwrap();
        }
        assert!(d.stats().observations() > 0);
        d.reset_stats();
        assert_eq!(d.stats().observations(), 0);
        // Next verdict should be warming-up again.
        let v = d.process([0.5, 1.0]).unwrap();
        assert!(!v.ready());
    }

    #[test]
    fn accessors_expose_inner_state() {
        let d = detector::<4>(8);
        assert_eq!(d.forest().num_trees(), 50);
        assert_eq!(d.forest_config().sample_size, 64);
        assert_eq!(d.thresholded_config().min_observations, 8);
        assert_eq!(d.stats().observations(), 0);
    }
}
