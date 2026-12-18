//! Aggregate root: orchestrates `N` `(RandomCutTree<D>, ReservoirSampler)`
//! pairs sharing a single refcounted [`PointStore<D>`].
//!
//! `update(point)` validates dimensionality + finiteness, registers the
//! point in the store, then offers it to every tree's sampler. On
//! `Inserted` the point is added to the tree; on `Replaced(evicted)`
//! the evicted point is deleted from the tree first; on `Rejected`
//! the tree is left untouched. After the pass, any point that no
//! tree adopted is dropped from the store.
//!
//! `score(point)` and `attribution(point)` walk every tree's
//! `traverse` with a fresh visitor and average the per-tree outputs -
//! matching the AWS spec ("average across trees").

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
#[allow(unused_imports)]
use num_traits::Float;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::config::RcfConfig;
use crate::domain::point::ensure_finite;
use crate::error::{RcfError, RcfResult};
use crate::forest::point_store::PointStore;
use crate::sampler::ReservoirSampler;
use crate::tree::{PointAccessor, RandomCutTree};

/// Per-tree state: tree + sampler + dedicated RNG. The dedicated
/// RNG is what unlocks parallel insertion under the `parallel`
/// feature - every tree advances its own deterministic stream,
/// seeded once at construction from the master forest seed.
type TreeSlot<const D: usize> = (RandomCutTree<D>, ReservoirSampler, ChaCha8Rng);

/// Random Cut Forest aggregate over `D`-dimensional points.
///
/// # Examples
///
/// ```
/// use anomstream_core::ForestBuilder;
///
/// let mut forest = ForestBuilder::<2>::new()
///     .num_trees(50)
///     .sample_size(16)
///     .seed(2026)
///     .build()
///     .unwrap();
/// for i in 0..32 {
///     let v = f64::from(i) * 0.01;
///     forest.update([v, v + 0.5]).unwrap();
/// }
/// let score: f64 = forest.score(&[10.0, 10.0]).unwrap().into();
/// assert!(score >= 0.0);
/// ```
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "RandomCutForestWire<D>"))]
pub struct RandomCutForest<const D: usize> {
    /// Validated configuration.
    config: RcfConfig,
    /// Per-tree state: `(tree, sampler, rng)` triples - one entry per
    /// tree. Each tree owns a dedicated `ChaCha8Rng` seeded from the
    /// master forest seed at construction so parallel insert paths
    /// never share RNG state.
    trees: Vec<TreeSlot<D>>,
    /// Refcounted store shared across every tree.
    point_store: PointStore<D>,
    /// Total number of `update` calls observed.
    updates_seen: u64,
    /// Optional dedicated rayon thread pool, built from
    /// `config.num_threads` when the `parallel` feature is enabled
    /// and the config requested a custom pool size. Skipped from
    /// serde - deserialised forests fall back to rayon's global
    /// pool until the next [`from_config`](Self::from_config)-style
    /// rebuild.
    #[cfg(feature = "parallel")]
    #[cfg_attr(feature = "serde", serde(skip))]
    pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    /// Observability sink - every public operation emits counters,
    /// gauges, and histogram observations into it. Defaults to a
    /// shared [`crate::NoopSink`] so a detector without an attached
    /// sink pays only an inlined no-op per event.
    #[cfg(feature = "std")]
    #[cfg_attr(
        feature = "serde",
        serde(skip, default = "crate::metrics::default_sink")
    )]
    metrics: std::sync::Arc<dyn crate::metrics::MetricsSink>,
    /// Optional per-point timestamps captured by [`Self::update_at`]
    /// / [`Self::update_indexed_at`]. Keyed by the `point_idx`
    /// returned at insertion time. Populated only when the caller
    /// opts in via the `_at` APIs - the classic
    /// [`Self::update`] path never touches this map. Cleaned up
    /// whenever a slot's reservoir refcount drops to zero
    /// (reservoir eviction or explicit [`Self::delete`]).
    #[cfg_attr(feature = "serde", serde(default))]
    timestamps: alloc::collections::BTreeMap<usize, u64>,
}

/// Wire image of [`RandomCutForest`]: the serialised fields in the
/// same order, decoded first and admitted only once
/// [`RandomCutForest::try_from`] has checked them. Every path that
/// rebuilds a forest - postcard, JSON, a forest nested in a
/// thresholded detector or a tenant pool - goes through that check,
/// so a crafted snapshot fails to load instead of panicking or
/// looping on first use.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct RandomCutForestWire<const D: usize> {
    /// See [`RandomCutForest::config`].
    config: RcfConfig,
    /// See [`RandomCutForest::trees`].
    trees: Vec<TreeSlot<D>>,
    /// See [`RandomCutForest::point_store`].
    point_store: PointStore<D>,
    /// See [`RandomCutForest::updates_seen`].
    updates_seen: u64,
    /// See [`RandomCutForest::timestamps`].
    #[serde(default)]
    timestamps: alloc::collections::BTreeMap<usize, u64>,
}

#[cfg(feature = "serde")]
impl<const D: usize> TryFrom<RandomCutForestWire<D>> for RandomCutForest<D> {
    type Error = RcfError;

    /// Check the cross-structure invariants a snapshot must hold:
    /// one tree per configured tree, each sampler and tree describing
    /// the same live points, and every point's refcount equal to the
    /// number of trees sampling it.
    fn try_from(w: RandomCutForestWire<D>) -> RcfResult<Self> {
        fn broken(msg: impl core::fmt::Display) -> RcfError {
            RcfError::DeserializationFailed(format!("RandomCutForest: {msg}"))
        }
        if w.trees.len() != w.config.num_trees {
            return Err(broken(format!(
                "{} tree(s) for num_trees {}",
                w.trees.len(),
                w.config.num_trees
            )));
        }
        w.point_store.validate_restored()?;
        let slots = w.point_store.capacity();
        let mut holders = vec![0_u32; slots];
        let mut seen = vec![false; slots];
        for (tree, sampler, _) in &w.trees {
            sampler.validate_restored(w.config.sample_size)?;
            tree.validate_restored(&|i| w.point_store.is_live(i))?;
            seen.fill(false);
            for idx in sampler.iter_indices() {
                if !w.point_store.is_live(idx) || seen[idx] || !tree.contains(idx) {
                    return Err(broken(format!(
                        "sampler holds point {idx}, which is dead, repeated or absent from its tree"
                    )));
                }
                seen[idx] = true;
                holders[idx] += 1;
            }
            if tree.distinct_point_count() != sampler.len() {
                return Err(broken(format!(
                    "tree indexes {} point(s), its sampler holds {}",
                    tree.distinct_point_count(),
                    sampler.len()
                )));
            }
        }
        for (idx, &held) in holders.iter().enumerate() {
            if w.point_store.is_live(idx) && w.point_store.ref_count(idx) != held {
                return Err(broken(format!(
                    "point {idx} has refcount {} but {held} tree(s) sample it",
                    w.point_store.ref_count(idx)
                )));
            }
        }
        if let Some((&idx, _)) = w
            .timestamps
            .iter()
            .find(|(i, _)| !w.point_store.is_live(**i))
        {
            return Err(broken(format!("timestamp recorded for dead point {idx}")));
        }
        Ok(Self {
            config: w.config,
            trees: w.trees,
            point_store: w.point_store,
            updates_seen: w.updates_seen,
            #[cfg(feature = "parallel")]
            pool: None,
            #[cfg(feature = "std")]
            metrics: crate::metrics::default_sink(),
            timestamps: w.timestamps,
        })
    }
}

#[allow(clippy::missing_fields_in_debug)] // Bounded summary - see method docstring.
impl<const D: usize> core::fmt::Debug for RandomCutForest<D> {
    /// Prints a bounded summary - forest shape, update count,
    /// live-point total - instead of the derived dump of every
    /// tree node, reservoir sample, and per-tree RNG state.
    /// `{:?}` on a default-configured forest would otherwise emit
    /// several MiB of numbers.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RandomCutForest")
            .field("D", &D)
            .field("num_trees", &self.config.num_trees)
            .field("sample_size", &self.config.sample_size)
            .field("time_decay", &self.config.time_decay)
            .field("updates_seen", &self.updates_seen)
            .field("live_points", &self.point_store.live_count())
            .finish()
    }
}

impl<const D: usize> RandomCutForest<D> {
    /// Construct a forest from a pre-validated [`RcfConfig`]. Public
    /// callers should go through
    /// [`crate::ForestBuilder::build`](crate::ForestBuilder::build).
    ///
    /// # Errors
    ///
    /// Propagates failures from the underlying tree, sampler and
    /// point-store constructors.
    pub fn from_config(config: RcfConfig) -> RcfResult<Self> {
        // Belt-and-braces: `ForestBuilder::build` already runs both
        // checks, but any direct `from_config` caller must also see
        // a mismatched `feature_scales` length rejected up front.
        config.validate_feature_scales_dimension(D)?;
        // Master RNG only used to seed per-tree RNGs deterministically.
        let mut master = if let Some(seed) = config.seed {
            ChaCha8Rng::seed_from_u64(seed)
        } else {
            let mut bytes = [0_u8; 8];
            getrandom::fill(&mut bytes).map_err(|e| {
                RcfError::InvalidConfig(
                    format!("OS RNG unavailable for seed-less forest construction: {e}").into(),
                )
            })?;
            ChaCha8Rng::seed_from_u64(u64::from_le_bytes(bytes))
        };

        let mut trees: Vec<TreeSlot<D>> = Vec::with_capacity(config.num_trees);
        for _ in 0..config.num_trees {
            let tree =
                RandomCutTree::<D>::new(u32::try_from(config.sample_size).map_err(|_| {
                    RcfError::InvalidConfig(
                        format!("sample_size {} exceeds u32::MAX", config.sample_size).into(),
                    )
                })?)?;
            let sampler = ReservoirSampler::with_initial_accept_fraction(
                config.sample_size,
                config.time_decay,
                config.initial_accept_fraction,
            )?;
            let tree_rng = ChaCha8Rng::seed_from_u64(master.next_u64());
            trees.push((tree, sampler, tree_rng));
        }

        let point_store = PointStore::<D>::new()?;

        #[cfg(feature = "parallel")]
        let pool = match config.num_threads {
            Some(n) => Some(std::sync::Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .map_err(|e| {
                        RcfError::InvalidConfig(
                            format!("rayon ThreadPool build failed for num_threads={n}: {e}")
                                .into(),
                        )
                    })?,
            )),
            None => None,
        };

        Ok(Self {
            config,
            trees,
            point_store,
            updates_seen: 0,
            #[cfg(feature = "parallel")]
            pool,
            #[cfg(feature = "std")]
            metrics: crate::metrics::default_sink(),
            timestamps: alloc::collections::BTreeMap::new(),
        })
    }

    /// Install a [`crate::MetricsSink`] - every subsequent public
    /// op emits counters / gauges / histograms into it. Zero-cost
    /// when the default [`crate::NoopSink`] is kept.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn with_metrics_sink(
        mut self,
        sink: std::sync::Arc<dyn crate::metrics::MetricsSink>,
    ) -> Self {
        use crate::metrics::names;
        #[allow(clippy::cast_precision_loss)]
        sink.set_gauge(names::FOREST_TREES, self.trees.len() as f64);
        self.metrics = sink;
        self
    }

    /// Read-only handle to the installed sink - mainly for tests.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn metrics_sink(&self) -> &std::sync::Arc<dyn crate::metrics::MetricsSink> {
        &self.metrics
    }

    /// Read-only access to the validated config.
    #[must_use]
    pub fn config(&self) -> &RcfConfig {
        &self.config
    }

    /// Apply the configured per-dim multiplicative
    /// [`RcfConfig::feature_scales`] to `point` and return the scaled
    /// copy. When no scales are configured, returns `*point`. Exposed
    /// to the crate so helpers living outside `forest::` (notably
    /// [`crate::attribution_stability`]) can pre-scale caller
    /// queries through the same path the forest uses internally.
    ///
    /// Silently passes through when the resolved scales length does
    /// not match `D` - the invariant is enforced at build time, but
    /// snapshot-loaded forests that bypass validation must still
    /// behave predictably.
    #[must_use]
    pub(crate) fn scale_point_copy(&self, point: &[f64; D]) -> [f64; D] {
        match &self.config.feature_scales {
            Some(scales) if scales.len() == D => {
                let mut out = *point;
                for (p, s) in out.iter_mut().zip(scales.iter()) {
                    *p *= s;
                }
                out
            }
            _ => *point,
        }
    }

    /// Number of trees in the forest.
    #[must_use]
    pub fn num_trees(&self) -> usize {
        self.trees.len()
    }

    /// Per-tree reservoir capacity.
    #[must_use]
    pub fn sample_size(&self) -> usize {
        self.config.sample_size
    }

    /// Per-point dimensionality (compile-time `D`).
    #[must_use]
    #[inline]
    pub const fn dimension(&self) -> usize {
        D
    }

    /// Total number of [`update`](Self::update) calls observed.
    #[must_use]
    pub fn updates_seen(&self) -> u64 {
        self.updates_seen
    }

    /// Borrow the underlying point store. Used by tests, persistence
    /// and diagnostics.
    #[must_use]
    pub fn point_store(&self) -> &PointStore<D> {
        &self.point_store
    }

    /// Borrow the per-tree `(tree, sampler, rng)` triples. Used by
    /// tests and persistence.
    #[must_use]
    pub fn trees(&self) -> &[TreeSlot<D>] {
        &self.trees
    }

    /// Metered [`ensure_finite`] - bumps the `REJECTED_NAN_TOTAL`
    /// counter on the installed sink before propagating the error.
    /// Upstream bad-data volume is a first-class SOC signal.
    #[inline]
    #[cfg_attr(not(feature = "std"), allow(clippy::unused_self))]
    fn ensure_finite_metered(&self, point: &[f64; D]) -> RcfResult<()> {
        match ensure_finite(point) {
            Ok(()) => Ok(()),
            Err(e) => {
                #[cfg(feature = "std")]
                self.metrics
                    .inc_counter(crate::metrics::names::REJECTED_NAN_TOTAL, 1);
                Err(e)
            }
        }
    }

    /// Memory estimate (in bytes) of the forest's payload: point
    /// store + per-tree node arenas
    /// ([`crate::NodeStore::heap_bytes_for`]) + per-tree sampler
    /// heaps + per-tree RNG state.
    #[must_use]
    pub fn memory_estimate(&self) -> usize {
        let mut total = self.point_store.memory_estimate();
        for (_, sampler, _) in &self.trees {
            total += sampler.capacity() * 16;
            total += core::mem::size_of::<ChaCha8Rng>();
        }
        // Node arenas, sized from the real storage types: they
        // follow `D` and the `packed-cut` feature.
        total +=
            self.trees.len() * crate::tree::NodeStore::<D>::heap_bytes_for(self.config.sample_size);
        total
    }

    /// Stream a new `point` through the forest.
    ///
    /// # Errors
    ///
    /// - [`RcfError::NaNValue`] when `point` contains a non-finite component.
    /// - Propagates failures from the underlying tree, sampler and
    ///   point-store calls.
    ///
    /// # Panics
    ///
    /// Never. The internal `expect("just-added point must be present")`
    /// is unreachable: [`PointStore::add`] returned the index in the
    /// preceding line, so the slot is guaranteed live.
    pub fn update(&mut self, point: [f64; D]) -> RcfResult<()> {
        let scaled = self.scale_point_copy(&point);
        self.insert_point(scaled)?;
        Ok(())
    }

    /// Same as [`Self::update`] but returns the `point_idx` assigned
    /// to the freshly inserted point. Callers that want to later
    /// retract a specific observation (SOC false-positive
    /// annotation, scripted unit-test fixtures, …) should track the
    /// index they receive here and hand it to [`Self::delete`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::update`].
    pub fn update_indexed(&mut self, point: [f64; D]) -> RcfResult<usize> {
        let scaled = self.scale_point_copy(&point);
        self.insert_point(scaled)
    }

    /// Insert `point` and tag it with `timestamp` - a caller-
    /// supplied monotonic sequence or epoch value. The timestamp
    /// feeds the [`Self::delete_before`] retention path so callers
    /// can prune history by age (GDPR, `NIS2` data-retention
    /// windows, forensic replay of a specific window).
    ///
    /// Timestamps are tracked in a side-map keyed by the fresh
    /// `point_idx`; the map entry is dropped automatically when the
    /// reservoir evicts the point or [`Self::delete`] retracts it.
    ///
    /// # Errors
    ///
    /// Same as [`Self::update`].
    pub fn update_at(&mut self, point: [f64; D], timestamp: u64) -> RcfResult<()> {
        let idx = self.update_indexed_at(point, timestamp)?;
        let _ = idx;
        Ok(())
    }

    /// [`Self::update_at`] variant that returns the fresh `point_idx`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::update_indexed`].
    pub fn update_indexed_at(&mut self, point: [f64; D], timestamp: u64) -> RcfResult<usize> {
        let idx = self.update_indexed(point)?;
        // Only record the timestamp if the store still holds the
        // slot - a sample_size=0 forest or an immediately-rejected
        // reservoir drops the point via `drop_unreferenced`, in
        // which case there is no live idx to tag.
        if self.point_store.ref_count(idx) > 0 {
            self.timestamps.insert(idx, timestamp);
        }
        Ok(idx)
    }

    /// Retract every point whose tracked timestamp is strictly less
    /// than `cutoff`. Returns the number of indices deleted.
    ///
    /// Points inserted via the classic [`Self::update`] /
    /// [`Self::update_indexed`] path (no timestamp) are ignored -
    /// retention requires the caller to have opted into the `_at`
    /// APIs.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::delete`] failures.
    pub fn delete_before(&mut self, cutoff: u64) -> RcfResult<usize> {
        let victims: Vec<usize> = self
            .timestamps
            .iter()
            .filter_map(|(idx, ts)| if *ts < cutoff { Some(*idx) } else { None })
            .collect();
        let mut removed = 0_usize;
        for idx in victims {
            if self.delete(idx)? {
                removed = removed.saturating_add(1);
            }
            // Even if delete reported `false` (e.g. the point was
            // already evicted and the side-map is stale), scrub the
            // dangling timestamp so subsequent `delete_before` calls
            // do not rescan it.
            self.timestamps.remove(&idx);
        }
        Ok(removed)
    }

    /// Timestamp recorded for `point_idx`, or `None` when the slot
    /// was inserted without a timestamp / has been evicted.
    #[must_use]
    pub fn point_timestamp(&self, point_idx: usize) -> Option<u64> {
        self.timestamps.get(&point_idx).copied()
    }

    /// Oldest tracked timestamp still live in the forest, or `None`
    /// when no timestamped points remain.
    #[must_use]
    pub fn oldest_timestamp(&self) -> Option<u64> {
        self.timestamps.values().min().copied()
    }

    /// Newest tracked timestamp still live in the forest.
    #[must_use]
    pub fn newest_timestamp(&self) -> Option<u64> {
        self.timestamps.values().max().copied()
    }

    /// Number of timestamped points currently tracked.
    #[must_use]
    pub fn tracked_timestamps(&self) -> usize {
        self.timestamps.len()
    }

    /// Attach `timestamp` to a specific `point_idx` after the fact -
    /// used by higher-level wrappers (e.g.
    /// [`crate::ThresholdedForest::process_indexed_at`]) that cannot
    /// route their insertion through [`Self::update_indexed_at`]
    /// because the scoring path is mixed into the update. Overwrites
    /// any previous timestamp on the same index.
    pub fn set_point_timestamp(&mut self, point_idx: usize, timestamp: u64) {
        self.timestamps.insert(point_idx, timestamp);
    }

    /// Core insertion body - performs the full `update` pipeline and
    /// returns the freshly assigned `point_idx`. Shared by
    /// [`Self::update`] and [`Self::update_indexed`] so the hot-path
    /// logic lives in exactly one place.
    fn insert_point(&mut self, point: [f64; D]) -> RcfResult<usize> {
        self.ensure_finite_metered(&point)?;

        let new_idx = self.point_store.add(point)?;

        let Self {
            trees,
            point_store,
            timestamps,
            #[cfg(feature = "parallel")]
            pool,
            ..
        } = self;

        // The serial walk reclaims evicted slots as it goes. The
        // fanned-out walk only reads the store, so its evictions come
        // back as a list and are reclaimed here, single-threaded.
        // Entering the dedicated pool costs a thread hop, paid only on
        // that arm.
        #[cfg(feature = "parallel")]
        {
            if update_fan_out_pays(trees.len(), D) {
                let store: &PointStore<D> = point_store;
                let pending_frees = match pool.as_deref() {
                    Some(p) => p.install(|| update_trees_parallel(trees, store, new_idx))?,
                    None => update_trees_parallel(trees, store, new_idx)?,
                };
                for evicted in pending_frees {
                    point_store.set_free(evicted)?;
                    timestamps.remove(&evicted);
                }
            } else {
                update_trees_serial(trees, point_store, timestamps, new_idx)?;
            }
        }

        #[cfg(not(feature = "parallel"))]
        update_trees_serial(trees, point_store, timestamps, new_idx)?;

        if point_store.ref_count(new_idx) == 0 {
            point_store.drop_unreferenced(new_idx)?;
            timestamps.remove(&new_idx);
        }

        self.updates_seen = self.updates_seen.saturating_add(1);
        #[cfg(feature = "std")]
        self.metrics
            .inc_counter(crate::metrics::names::UPDATES_TOTAL, 1);
        Ok(new_idx)
    }

    /// Retract a previously inserted point from every tree that
    /// currently holds it.
    ///
    /// Returns `true` when at least one tree's reservoir held
    /// `point_idx` and the point was evicted. Returns `false` when
    /// no tree had the point (already evicted by the reservoir, or
    /// the index was never observed in the first place).
    ///
    /// Use this to handle SOC-driven false-positive retractions -
    /// a window that an analyst marks as benign post-hoc should no
    /// longer baseline the detector.
    ///
    /// # Errors
    ///
    /// Propagates [`crate::RandomCutTree::delete`] and
    /// [`PointStore`] failures.
    pub fn delete(&mut self, point_idx: usize) -> RcfResult<bool> {
        #[cfg(feature = "parallel")]
        let pool = self.pool.clone();

        let Self {
            trees,
            point_store,
            timestamps,
            ..
        } = self;
        let store: &PointStore<D> = point_store;

        #[cfg(feature = "parallel")]
        let (removed_from_any, went_to_zero) =
            if let Some(p) = pool.as_deref().filter(|_| fan_out_pays(trees.len(), D)) {
                p.install(|| delete_from_trees(trees, store, point_idx))?
            } else {
                delete_from_trees(trees, store, point_idx)?
            };

        #[cfg(not(feature = "parallel"))]
        let (removed_from_any, went_to_zero) = delete_from_trees(trees, store, point_idx)?;

        if went_to_zero {
            point_store.set_free(point_idx)?;
            timestamps.remove(&point_idx);
        }
        #[cfg(feature = "std")]
        if removed_from_any {
            self.metrics
                .inc_counter(crate::metrics::names::DELETES_TOTAL, 1);
        }
        Ok(removed_from_any)
    }

    /// Retract every point whose stored value bit-matches `point`.
    /// Returns the number of indices actually deleted - zero when no
    /// reservoir currently holds a matching observation.
    ///
    /// The match is strictly bit-for-bit: a point that was stored
    /// as `0.1_f64 + 0.2_f64` will not match a caller-supplied
    /// `0.3_f64`. Callers that cannot guarantee identical source
    /// arithmetic should track the `point_idx` from
    /// [`Self::update_indexed`] and call [`Self::delete`] directly.
    ///
    /// Cost: O(`num_trees` · `sample_size`) to enumerate candidate
    /// indices, plus one `delete` per match.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::delete`] errors.
    pub fn delete_by_value(&mut self, point: &[f64; D]) -> RcfResult<usize> {
        self.ensure_finite_metered(point)?;
        // Stored points live in the forest's scaled space - scale
        // the caller query so the bit-exact comparison matches.
        let scaled = self.scale_point_copy(point);
        let probe: &[f64; D] = &scaled;
        // Bitmap dedup - same optimisation as `forensic_baseline`.
        let capacity = self.point_store.capacity();
        let mut seen = vec![false; capacity];
        for (_, sampler, _) in &self.trees {
            for idx in sampler.iter_indices() {
                if idx < capacity {
                    seen[idx] = true;
                }
            }
        }
        let matching: Vec<usize> = seen
            .iter()
            .enumerate()
            .filter_map(|(idx, hit)| {
                if *hit && self.point_store.point(idx) == Some(probe) {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();
        let mut removed = 0_usize;
        for idx in matching {
            if self.delete(idx)? {
                removed = removed.saturating_add(1);
            }
        }
        Ok(removed)
    }
}

mod fanout;
mod mutation;
mod scoring;
mod walks;

#[cfg(feature = "parallel")]
use fanout::{fan_out_pays, update_fan_out_pays};
#[cfg(feature = "parallel")]
use mutation::update_trees_parallel;
use mutation::{delete_from_trees, update_trees_serial};

// Compile-time Send + Sync assertions.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    assert_send::<RandomCutForest<4>>();
    assert_sync::<RandomCutForest<4>>();
    assert_send::<PointStore<4>>();
    assert_sync::<PointStore<4>>();
};

#[cfg(test)]
#[allow(clippy::float_cmp, clippy::cast_precision_loss, clippy::cast_lossless)]
// Tests assert deterministic values + cast small bounded counters.
mod tests;
