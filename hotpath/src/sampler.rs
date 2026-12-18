//! Stride-based or per-flow-hash update sampler.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anomstream_core::metrics::{MetricsSink, default_sink, names};

use crate::counters::{Padded, Slot, StripedPair};
use crate::siphash::siphash13_u64;

/// Stride-based or per-flow-hash update sampler.
///
/// Accepts `1 / keep_every_n` of the offered updates. The sampler
/// itself never touches the forest - callers invoke `accept_*`
/// before calling [`anomstream_core::RandomCutForest::update`].
///
/// `keep_every_n = 0` and `keep_every_n = 1` both disable sampling
/// (every offer is accepted). Values `>= 2` gate proportionally.
#[derive(Debug)]
#[non_exhaustive]
pub struct UpdateSampler {
    /// Divisor: keep `1 / keep_every_n` offered updates.
    keep_every_n: u32,
    /// Monotonic stride counter for [`Self::accept_stride`]. One
    /// sequence shared by every thread by definition, so it is kept
    /// off the line holding the read-only configuration.
    counter: Padded<AtomicU64>,
    /// Accepted ([`Slot::Pass`]) and rejected ([`Slot::Stop`])
    /// offers, striped per thread.
    counts: StripedPair,
    /// Per-sampler 128-bit `SipHash-1-3` key used by
    /// [`Self::accept_hash`]. When set, the caller-supplied
    /// `flow_hash` goes through the keyed PRF before the modulo
    /// decision, so the admission boundary is unpredictable to an
    /// attacker who can observe or influence their own `flow_hash`
    /// but cannot learn the key. `None` keeps the deterministic
    /// behaviour of [`Self::new`].
    mix_key: Option<[u64; 2]>,
    /// Observability sink - emitted every [`crate::METRICS_BATCH_SIZE`]
    /// hot-path calls (in-process atomic counters stay bit-exact
    /// every call). Defaults to [`anomstream_core::NoopSink`].
    metrics: Arc<dyn MetricsSink>,
}

impl UpdateSampler {
    /// Build a sampler keeping 1 offer out of every `keep_every_n`.
    /// `0` and `1` disable sampling (every offer accepted).
    ///
    /// **`accept_hash` admission is deterministic without a
    /// per-sampler secret** - an attacker who can probe the
    /// admission decision on a known `flow_hash` can spray
    /// 5-tuples whose hash lands on the admitted residue class
    /// and poison the reservoir. For internet-facing ingress,
    /// prefer [`Self::new_keyed`] which seeds the secret from
    /// `getrandom` at construction.
    #[must_use]
    pub fn new(keep_every_n: u32) -> Self {
        Self {
            keep_every_n,
            counter: Padded::default(),
            counts: StripedPair::default(),
            mix_key: None,
            metrics: default_sink(),
        }
    }

    /// Keyed variant - same ratio semantics as [`Self::new`] but
    /// with a per-sampler secret mix applied to every
    /// [`Self::accept_hash`] input. Defeats the deterministic-
    /// admission poisoning vector (MITRE ATLAS `AML.T0020`): the
    /// attacker can't steer their own flow hash into the admitted
    /// residue class without knowing the per-sampler mix keys,
    /// which are seeded from the OS CSPRNG at construction and
    /// never leave the process.
    ///
    /// # Errors
    ///
    /// Propagates [`getrandom::Error`] when the OS entropy source
    /// is unavailable (embedded / chroot without `/dev/urandom`).
    ///
    /// # Panics
    ///
    /// Never in practice - the two `try_into().expect(...)` calls
    /// unwrap a compile-time known 8-byte slice taken from a
    /// 16-byte buffer.
    pub fn new_keyed(keep_every_n: u32) -> Result<Self, getrandom::Error> {
        let mut buf = [0_u8; 16];
        getrandom::fill(&mut buf)?;
        let k0 = u64::from_le_bytes(buf[0..8].try_into().expect("16 bytes"));
        let k1 = u64::from_le_bytes(buf[8..16].try_into().expect("16 bytes"));
        Ok(Self::new_keyed_with_seeds(keep_every_n, k0, k1))
    }

    /// Caller-supplied-seed variant of [`Self::new_keyed`] - for
    /// restricted environments where `getrandom` is unavailable
    /// (early-boot embedded, chroot without `/dev/urandom`,
    /// `wasm32-unknown-unknown` without a JS host) **or** for
    /// reproducible / snapshot-replayable test fixtures.
    ///
    /// `(k1, k2)` form the 128-bit `SipHash-1-3` key, used as given.
    /// Any pair is a valid key, but a publicly-known one - `(0, 0)`
    /// in a test fixture, say - gives the per-sampler-secret defence
    /// against `AML.T0020` poisoning sprays away. **Do not** use a
    /// guessable seed in production; in that case prefer
    /// [`Self::new`], which advertises its deterministic admission
    /// behaviour explicitly.
    ///
    /// # Production seed sourcing
    ///
    /// When `getrandom` is unavailable, derive `k1` / `k2` from a
    /// local entropy source the deployment trusts: a
    /// configuration-file secret backed by a KMS, an HSM-derived
    /// session key, or boot-time RDRAND. Anything is acceptable as
    /// long as the attacker who can probe the admission decision
    /// cannot recover the seed.
    #[must_use]
    pub fn new_keyed_with_seeds(keep_every_n: u32, k1: u64, k2: u64) -> Self {
        Self {
            keep_every_n,
            counter: Padded::default(),
            counts: StripedPair::default(),
            mix_key: Some([k1, k2]),
            metrics: default_sink(),
        }
    }

    /// Install a metrics sink - every `accept_*` call emits an
    /// accepted/rejected counter through it. Chain-style builder.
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

    /// Whether this sampler was built with a keyed mix.
    #[must_use]
    pub fn is_keyed(&self) -> bool {
        self.mix_key.is_some()
    }

    /// Configured ratio denominator.
    #[must_use]
    pub fn keep_every_n(&self) -> u32 {
        self.keep_every_n
    }

    /// Stride-based decision - every `keep_every_n`-th offer lands.
    /// Call order-dependent: counter increments on every invocation.
    /// Cheap (one atomic fetch-add) but not flow-aware.
    pub fn accept_stride(&self) -> bool {
        if self.keep_every_n <= 1 {
            self.counts.record(
                Slot::Pass,
                &self.metrics,
                names::HOT_PATH_SAMPLER_ACCEPTED_TOTAL,
            );
            return true;
        }
        let n = self.counter.value.fetch_add(1, Ordering::Relaxed);
        let keep = u64::from(self.keep_every_n);
        let ok = n.is_multiple_of(keep);
        if ok {
            self.counts.record(
                Slot::Pass,
                &self.metrics,
                names::HOT_PATH_SAMPLER_ACCEPTED_TOTAL,
            );
        } else {
            self.counts.record(
                Slot::Stop,
                &self.metrics,
                names::HOT_PATH_SAMPLER_REJECTED_TOTAL,
            );
        }
        ok
    }

    /// Per-flow decision - flows with
    /// `keyed_mix(flow_hash) % keep_every_n == 0` are admitted,
    /// every other flow rejected in full. Deterministic across the
    /// sampler's lifetime **for that sampler**: the same flow
    /// always samples the same way, so the baseline keeps
    /// representative coverage of every sampled flow rather than
    /// slicing any single flow.
    ///
    /// The caller supplies `flow_hash` - typically a 64-bit mix of
    /// 5-tuple bytes (`SipHash` / `FxHash` / custom). Quality of
    /// sampling only matters modulo `keep_every_n`.
    ///
    /// When the sampler was built via [`Self::new_keyed`] the hash
    /// goes through `SipHash-1-3` under the per-sampler key
    /// **before** the modulo, so the admission residue class is
    /// unpredictable without the key (defends against `AML.T0020`
    /// reservoir-poisoning sprays).
    pub fn accept_hash(&self, flow_hash: u64) -> bool {
        if self.keep_every_n <= 1 {
            self.counts.record(
                Slot::Pass,
                &self.metrics,
                names::HOT_PATH_SAMPLER_ACCEPTED_TOTAL,
            );
            return true;
        }
        let mixed = self.keyed_mix(flow_hash);
        let ok = mixed.is_multiple_of(u64::from(self.keep_every_n));
        if ok {
            self.counts.record(
                Slot::Pass,
                &self.metrics,
                names::HOT_PATH_SAMPLER_ACCEPTED_TOTAL,
            );
        } else {
            self.counts.record(
                Slot::Stop,
                &self.metrics,
                names::HOT_PATH_SAMPLER_REJECTED_TOTAL,
            );
        }
        ok
    }

    /// `SipHash-1-3` of `h` under the sampler key. Returns `h`
    /// unchanged when the sampler was built unkeyed (via
    /// [`Self::new`]) so the legacy `accept_hash` behaviour is
    /// preserved bit-for-bit.
    #[inline]
    fn keyed_mix(&self, h: u64) -> u64 {
        match self.mix_key {
            Some([k0, k1]) => siphash13_u64(k0, k1, h),
            None => h,
        }
    }

    /// Running total of accepted offers since construction.
    /// Bit-exact even when the [`MetricsSink`] view lags by up to
    /// [`crate::METRICS_BATCH_SIZE`] increments.
    #[must_use]
    pub fn accepted_total(&self) -> u64 {
        self.counts.total(Slot::Pass)
    }

    /// Running total of rejected offers since construction.
    /// Bit-exact independent of sink-side batching.
    #[must_use]
    pub fn rejected_total(&self) -> u64 {
        self.counts.total(Slot::Stop)
    }

    /// Drain the residue (≤ [`crate::METRICS_BATCH_SIZE`] − 1 increments
    /// per counter) that the batched fast paths have not yet
    /// emitted to the [`MetricsSink`]. Idempotent - call before
    /// process shutdown or before exporting a metrics snapshot
    /// the operator wants matched against [`Self::accepted_total`]
    /// / [`Self::rejected_total`].
    pub fn flush_metrics(&self) {
        self.counts.flush(
            Slot::Pass,
            &self.metrics,
            names::HOT_PATH_SAMPLER_ACCEPTED_TOTAL,
        );
        self.counts.flush(
            Slot::Stop,
            &self.metrics,
            names::HOT_PATH_SAMPLER_REJECTED_TOTAL,
        );
    }
}
