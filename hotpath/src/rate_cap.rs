//! Fixed-bucket per-prefix rate cap.

use core::num::{NonZeroU32, NonZeroU64};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use anomstream_core::metrics::{MetricsSink, default_sink, names};

use crate::counters::{Slot, StripedPair};
use crate::siphash::siphash13_u64;

/// Cache-line-padded `AtomicU32` - each bucket lives on its own
/// 64-byte cache line so concurrent `fetch_add`s on different
/// buckets do not bounce a shared line through the coherence
/// protocol. Footprint trade: 256 buckets × 64 B = 16 KiB
/// (vs 1 KiB unpadded). Worth it on the hot path where false
/// sharing measurably tanks multi-core throughput; the bench
/// `hot_path_prefix_cap/check_and_record_contended_8threads`
/// quantifies the gain.
#[repr(C, align(64))]
#[derive(Debug)]
pub(crate) struct PaddedBucket {
    /// Live counter. Surrounded by `align(64)` so adjacent
    /// buckets land on distinct cache lines.
    inner: AtomicU32,
}

/// Fixed-bucket per-prefix rate cap - bounds how many admissions a
/// single source prefix can push into the reservoir within a
/// rolling time window. Defends against the reservoir-poisoning
/// spray where an attacker floods the ingress from one IP prefix
/// hoping a fraction land in the reservoir via
/// [`crate::UpdateSampler::accept_hash`].
///
/// Implementation: 256 atomic `u32` buckets indexed by the low
/// byte of `prefix_hash`. Collisions are soft - the cap bounds
/// across the *bucket*, not the exact prefix. This trades a small
/// amount of cross-prefix interference for O(1) lock-free
/// check-and-record with bounded memory.
///
/// # Keyed buckets
///
/// That interference is a weapon when the bucket is predictable:
/// an attacker who knows which bucket a victim prefix lands in can
/// spend the victim's whole window from prefixes of their own,
/// and the victim's legitimate traffic is then capped. Build with
/// [`Self::new_keyed`] for internet-facing ingress - the bucket
/// becomes the low byte of `SipHash-1-3(prefix_hash)` under a
/// per-instance key, so which prefixes share a bucket is unknown
/// outside the process. [`Self::new`] keeps the unkeyed index.
///
/// # Soft over-admission window
///
/// [`Self::check_and_record`] is **lock-free**, not strictly
/// transactional: the bucket increment (`fetch_add`) and the
/// post-increment compare against [`Self::cap_per_window`] are
/// distinct atomics, so two concurrent admissions can both
/// increment past the cap before either notices and rolls back.
/// Each thread that lands on a bucket already at cap immediately
/// `fetch_sub`s its own increment to avoid permanent leakage,
/// but the brief over-admission window stays observable on
/// multi-core load. The empirical bound under stress (see
/// `prefix_rate_cap_concurrent_rollover_holds_hard_cap`) is
/// roughly `4 × cap_per_window` per bucket per window - design
/// the cap with that slack baked in (e.g. set the operator-facing
/// "max 25 admits / window" by passing `cap_per_window = 6`).
///
/// # Example
///
/// ```ignore
/// use core::num::{NonZeroU32, NonZeroU64};
/// use anomstream_hotpath::PrefixRateCap;
///
/// let cap = PrefixRateCap::new(
///     NonZeroU32::new(100).unwrap(),
///     NonZeroU64::new(1_000).unwrap(),
/// );
/// let now_ms = /* wall-clock */;
/// if cap.check_and_record(flow_prefix_hash, now_ms) {
///     forest.update(point)?;
/// }
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub struct PrefixRateCap {
    /// Per-bucket admit counter, cache-line padded to defeat
    /// false sharing. 256 buckets × 64 B = 16 KiB total.
    buckets: [PaddedBucket; Self::BUCKETS],
    /// Caller clock at which the current window opened, plus one
    /// (`0` means no window has opened yet). The next
    /// `check_and_record` past `+ window_ms` atomically resets the
    /// buckets.
    window_start_ms: AtomicU64,
    /// Window length. Cap counts reset every `window_ms`.
    window_ms: u64,
    /// Maximum admits per bucket per window. `0` means cap
    /// disabled - every call admits (set by [`Self::disabled`]).
    cap_per_window: u32,
    /// `SipHash-1-3` key applied to `prefix_hash` before the bucket
    /// is chosen; `None` indexes by the raw low byte.
    bucket_key: Option<[u64; 2]>,
    /// Admitted ([`Slot::Pass`]) and capped ([`Slot::Stop`]) calls,
    /// striped per thread.
    counts: StripedPair,
    /// Observability sink - emitted every [`crate::METRICS_BATCH_SIZE`]
    /// hot-path calls (in-process atomic counters stay bit-exact
    /// every call).
    metrics: Arc<dyn MetricsSink>,
}

impl PrefixRateCap {
    /// Number of buckets. Compile-time constant; 256 buckets ×
    /// 64 B (cache-padded `AtomicU32`) = 16 KiB on 64-bit.
    pub const BUCKETS: usize = 256;

    /// Build a rate cap. Both arguments are typed `NonZero` so
    /// the previous footgun pair (`window_ms == 0` panics,
    /// `cap_per_window == 0` silently disabled the cap) is
    /// impossible to express. Use [`Self::disabled`] when the
    /// caller wants the always-admit mode explicitly.
    #[must_use]
    pub fn new(cap_per_window: NonZeroU32, window_ms: NonZeroU64) -> Self {
        Self::build(cap_per_window.get(), window_ms.get(), None)
    }

    /// Keyed variant of [`Self::new`] - the bucket of a prefix is
    /// chosen through `SipHash-1-3` under a key drawn from the OS
    /// CSPRNG, so an attacker cannot pick prefixes that share a
    /// victim's bucket. See the type-level `# Keyed buckets`.
    ///
    /// # Errors
    ///
    /// Propagates [`getrandom::Error`] when the OS entropy source
    /// is unavailable.
    ///
    /// # Panics
    ///
    /// Never in practice - the two `try_into().expect(...)` calls
    /// unwrap a compile-time known 8-byte slice taken from a
    /// 16-byte buffer.
    pub fn new_keyed(
        cap_per_window: NonZeroU32,
        window_ms: NonZeroU64,
    ) -> Result<Self, getrandom::Error> {
        let mut buf = [0_u8; 16];
        getrandom::fill(&mut buf)?;
        let k0 = u64::from_le_bytes(buf[0..8].try_into().expect("16 bytes"));
        let k1 = u64::from_le_bytes(buf[8..16].try_into().expect("16 bytes"));
        Ok(Self::new_keyed_with_seeds(
            cap_per_window,
            window_ms,
            k0,
            k1,
        ))
    }

    /// Caller-supplied-key variant of [`Self::new_keyed`], for
    /// environments without `getrandom` and for reproducible tests.
    /// The same seed-sourcing advice as
    /// [`crate::UpdateSampler::new_keyed_with_seeds`] applies: a key the
    /// attacker can guess gives the defence away.
    #[must_use]
    pub fn new_keyed_with_seeds(
        cap_per_window: NonZeroU32,
        window_ms: NonZeroU64,
        k0: u64,
        k1: u64,
    ) -> Self {
        Self::build(cap_per_window.get(), window_ms.get(), Some([k0, k1]))
    }

    /// Whether bucket selection is keyed.
    #[must_use]
    pub fn is_keyed(&self) -> bool {
        self.bucket_key.is_some()
    }

    /// Always-admit mode - every [`Self::check_and_record`] call
    /// returns `true` and increments [`Self::admitted_total`].
    /// `window_ms` still has to be non-zero (kept on the type for
    /// future-proofing - a re-enable path could repurpose it).
    #[must_use]
    pub fn disabled(window_ms: NonZeroU64) -> Self {
        Self::build(0, window_ms.get(), None)
    }

    /// Shared constructor - bypassed by [`Self::new`] /
    /// [`Self::disabled`] which guarantee the typed invariants.
    fn build(cap_per_window: u32, window_ms: u64, bucket_key: Option<[u64; 2]>) -> Self {
        // Cannot use `[PaddedBucket { ... }; 256]` because the
        // inner AtomicU32 is !Copy. Build via closure.
        let buckets: [PaddedBucket; Self::BUCKETS] = core::array::from_fn(|_| PaddedBucket {
            inner: AtomicU32::new(0),
        });
        Self {
            buckets,
            window_start_ms: AtomicU64::new(0),
            window_ms,
            cap_per_window,
            bucket_key,
            counts: StripedPair::default(),
            metrics: default_sink(),
        }
    }

    /// Install a metrics sink - every `check_and_record` call emits
    /// an admitted/capped counter through it.
    #[must_use]
    pub fn with_metrics_sink(mut self, sink: Arc<dyn MetricsSink>) -> Self {
        self.metrics = sink;
        self
    }

    /// Read-only handle to the installed sink.
    #[must_use]
    pub fn metrics_sink(&self) -> &Arc<dyn MetricsSink> {
        &self.metrics
    }

    /// Record an admission attempt and return `true` when the
    /// caller is allowed to proceed. Thread-safe, lock-free.
    ///
    /// Under concurrent load the window-rollover path runs a
    /// `compare_exchange_weak` loop until the timestamp either
    /// already sits inside the live window or this thread wins
    /// the reset. `Release` / `Acquire` ordering makes the bucket
    /// zero-fill happen-before any subsequent bucket `fetch_add`.
    ///
    /// **Soft over-admission window** - see the type-level docs.
    /// The `fetch_add` + cap-comparison sequence is two distinct
    /// atomics, so concurrent admissions can briefly exceed
    /// [`Self::cap_per_window`] before each thread that loses
    /// the race rolls its own increment back. Empirical bound is
    /// ≈ `4 × cap_per_window` per bucket per window under
    /// stress. Operators sizing the cap for a hard ceiling should
    /// configure `cap_per_window = ceiling / 4` (or shard the
    /// admission across multiple [`PrefixRateCap`] instances).
    pub fn check_and_record(&self, prefix_hash: u64, now_ms: u64) -> bool {
        if self.cap_per_window == 0 {
            self.counts.record(
                Slot::Pass,
                &self.metrics,
                names::HOT_PATH_PREFIX_ADMITTED_TOTAL,
            );
            return true;
        }
        // Atomically roll the window if needed. Loop until the
        // observed `start` is either still valid or we successfully
        // install `now` via CAS. The stored clock is shifted by one
        // so `0` stays free as the never-opened sentinel: a caller
        // whose clock starts at zero would otherwise read as "no
        // window" on every call of its first millisecond and reset
        // the whole bucket bank each time.
        let now = now_ms.saturating_add(1);
        loop {
            let start = self.window_start_ms.load(Ordering::Acquire);
            if start != 0 && now.saturating_sub(start) < self.window_ms {
                break;
            }
            // Peer-move on `Err` - just loop; `Ok` wins the reset.
            // Bounded by thread count; no livelock.
            if self
                .window_start_ms
                .compare_exchange_weak(start, now, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                // Winner - zero-fill the bucket bank. The
                // `Release` side of the successful CAS makes this
                // store visible to every peer whose subsequent
                // `fetch_add` acquires the updated
                // `window_start_ms`.
                for bucket in &self.buckets {
                    bucket.inner.store(0, Ordering::Relaxed);
                }
                break;
            }
        }
        let mixed = match self.bucket_key {
            Some([k0, k1]) => siphash13_u64(k0, k1, prefix_hash),
            None => prefix_hash,
        };
        #[allow(clippy::cast_possible_truncation)]
        let idx = (mixed as usize) & (Self::BUCKETS - 1);
        let prior = self.buckets[idx].inner.fetch_add(1, Ordering::Relaxed);
        if prior < self.cap_per_window {
            self.counts.record(
                Slot::Pass,
                &self.metrics,
                names::HOT_PATH_PREFIX_ADMITTED_TOTAL,
            );
            true
        } else {
            // Already over - roll back the increment so a late
            // window roll doesn't accumulate forever on this
            // bucket.
            self.buckets[idx].inner.fetch_sub(1, Ordering::Relaxed);
            self.counts.record(
                Slot::Stop,
                &self.metrics,
                names::HOT_PATH_PREFIX_CAPPED_TOTAL,
            );
            false
        }
    }

    /// Drain the batched-metrics residue (≤ [`crate::METRICS_BATCH_SIZE`] − 1
    /// increments per counter). Idempotent - call before shutdown
    /// or before exporting a metrics snapshot. In-process
    /// [`Self::admitted_total`] / [`Self::capped_total`] stay
    /// bit-exact independent of this call.
    pub fn flush_metrics(&self) {
        self.counts.flush(
            Slot::Pass,
            &self.metrics,
            names::HOT_PATH_PREFIX_ADMITTED_TOTAL,
        );
        self.counts.flush(
            Slot::Stop,
            &self.metrics,
            names::HOT_PATH_PREFIX_CAPPED_TOTAL,
        );
    }

    /// Lifetime admits that passed the cap.
    #[must_use]
    pub fn admitted_total(&self) -> u64 {
        self.counts.total(Slot::Pass)
    }

    /// Lifetime admits rejected because the bucket was at cap.
    #[must_use]
    pub fn capped_total(&self) -> u64 {
        self.counts.total(Slot::Stop)
    }

    /// Window length in milliseconds.
    #[must_use]
    pub fn window_ms(&self) -> u64 {
        self.window_ms
    }

    /// Cap per bucket per window.
    #[must_use]
    pub fn cap_per_window(&self) -> u32 {
        self.cap_per_window
    }
}
