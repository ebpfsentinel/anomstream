//! Hot-path integration primitives for `anomstream-core` callers that run on
//! latency-critical ingress paths (eBPF TC action, XDP, per-packet
//! anomaly classifier).
//!
//! A standalone public primitive: eBPFsentinel Enterprise, the
//! consumer of `anomstream-core` and `anomstream-triage`, does not
//! use this crate.
//!
//! The bare [`anomstream_core::RandomCutForest::update`] costs tens of
//! microseconds at the AWS-default `(100 trees, 256 samples, D = 16)`
//! config - an order of magnitude above the few-µs budget a TC action
//! has per packet at 10 Gbps+. (See `docs/performance.md` for current
//! figures; treat any absolute quoted here as indicative, since the
//! ensemble cost scales with `num_trees × D`.) Making `update` faster
//! hits diminishing returns; the architectural answer is to
//! **decouple** the score-on-path from the update-off-path and shed
//! low-value updates before they queue.
//!
//! This module ships two orthogonal building blocks:
//!
//! - [`UpdateSampler`] - stride or per-flow-hash decision
//!   "does this packet contribute to the reservoir?" - discards the
//!   rest before any RCF work. Per-flow sampling keeps the baseline
//!   shape (every flow has *some* representation) while cutting the
//!   update rate by the sampling ratio.
//! - [`update_channel`] - bounded MPSC channel carrying `[f64; D]` points
//!   from classifier threads to a **single dedicated updater
//!   thread**. The classifier thread `try_enqueue`s non-blockingly
//!   and scores against the *previous* forest snapshot; the updater
//!   thread drains the queue into `RandomCutForest::update` at its
//!   own cadence. Dropped points (queue full) are tallied for ops.
//!
//! Coarser `time_decay` is the third dial, but that's configured
//! directly on [`anomstream_core::ForestBuilder::time_decay`]; see
//! `docs/performance.md` for the trade-off.
//!
//! # Counter semantics
//!
//! All lifetime counters ([`UpdateSampler::accepted_total`],
//! `rejected_total`, `UpdateProducer::enqueued`, `dropped_total`,
//! [`PrefixRateCap::admitted_total`], `capped_total`) are striped:
//! each thread does `AtomicU64::fetch_add(1, Relaxed)` on a cache
//! line of its own among sixteen, and a read sums the stripes, so
//! the totals are exact while threads stop contending for one line.
//! The sums use wrapping addition and atomic `fetch_add` is
//! wrapping by definition - `profile.release.overflow-checks` does
//! not apply to atomic operations, so no panic can occur at
//! wrap-around. At `10 Gpps` sustained load a `u64` wraps in
//! roughly 58 years, well past any realistic deployment lifetime.
//! Export-and-reset cadence is therefore only needed when an
//! operator wants fine-grained delta metrics; no correctness
//! pressure exists to call `*_total_reset` at any particular
//! frequency.
//!
//! # Example: classifier + updater split
//!
//! ```ignore
//! use anomstream_core::{ForestBuilder, hot_path};
//! use std::thread;
//!
//! let mut forest = ForestBuilder::<16>::new()
//!     .num_trees(100)
//!     .sample_size(256)
//!     .seed(42)
//!     .build()?;
//!
//! let (producer, mut consumer) = hot_path::update_channel::<16>(4096);
//! let sampler = hot_path::UpdateSampler::new(8); // 1/8 per-flow
//!
//! // Updater thread.
//! thread::spawn(move || loop {
//!     let (ingested, errors) = consumer.try_drain(|p| forest.update(p));
//!     if ingested == 0 && errors == 0 {
//!         std::thread::sleep(std::time::Duration::from_millis(1));
//!     }
//! });
//!
//! // Classifier thread (hot path - runs per packet).
//! fn on_packet(
//!     features: [f64; 16],
//!     flow_hash: u64,
//!     sampler: &hot_path::UpdateSampler,
//!     producer: &hot_path::UpdateProducer<16>,
//! ) {
//!     if sampler.accept_hash(flow_hash) {
//!         let _ = producer.try_enqueue(features);
//!     }
//! }
//! ```

#![cfg(feature = "std")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::panic))]

mod channel;
mod counters;
mod rate_cap;
mod sampler;
mod siphash;

pub use channel::{
    UpdateConsumer, UpdateProducer, try_update_channel, try_update_channel_with_sink,
    update_channel, update_channel_with_sink,
};
pub use rate_cap::PrefixRateCap;
pub use sampler::UpdateSampler;

/// Hard ceiling on the [`update_channel`] capacity. The bounded
/// MPSC channel allocates `capacity * size_of::<[f64; D]>()` bytes
/// up front; at `D = 16` and `MAX_CHANNEL_CAPACITY = 1_048_576`
/// the worst-case per-channel footprint is 128 MiB - well above
/// any realistic ingress rate × drain-cadence product. The cap
/// exists to defeat caller-controlled OOM at construction; raise
/// it deliberately if a deployment really needs more in-flight
/// queue depth.
pub const MAX_CHANNEL_CAPACITY: usize = 1 << 20;

/// Number of hot-path operations between [`anomstream_core::metrics::MetricsSink`] flushes.
/// Per-call vtable dispatch on `Arc<dyn MetricsSink>` measurable
/// at line rate (≈13 ns × 12.5 Mpps ≈ 160 ms / s of clock burned
/// on dispatch alone). Buffering increments locally and flushing
/// every `METRICS_BATCH_SIZE` ops cuts that overhead by the same
/// factor while keeping the in-process [`core::sync::atomic::AtomicU64`] counters
/// (`accepted_total`, `enqueued_total`, …) bit-exact every call.
/// Sink lag at process-exit is bounded by `METRICS_BATCH_SIZE`
/// minus one - call [`UpdateSampler::flush_metrics`] /
/// [`UpdateProducer::flush_metrics`] / [`PrefixRateCap::flush_metrics`]
/// before shutdown to drain the residue.
pub const METRICS_BATCH_SIZE: u64 = 64;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests;
