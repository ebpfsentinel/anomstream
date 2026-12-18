//! Striped lifetime counters and cache-line padding shared by the three primitives.

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use anomstream_core::metrics::MetricsSink;

use crate::METRICS_BATCH_SIZE;

/// Number of cache-line stripes a [`StripedPair`] spreads its
/// counts over. Threads are dealt stripes round-robin, so up to this
/// many threads each write a line no other thread writes.
pub(crate) const STRIPES: usize = 16;

/// Hand the calling thread its stripe, assigned round-robin on the
/// thread's first counted call and kept for its lifetime.
#[inline]
pub(crate) fn stripe_index() -> usize {
    /// Next stripe to deal.
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        /// This thread's stripe.
        static STRIPE: usize = NEXT.fetch_add(1, Ordering::Relaxed) % STRIPES;
    }
    STRIPE.with(|s| *s)
}

/// Which of the two counters of a [`StripedPair`] an event lands on:
/// accepted or rejected, admitted or capped, enqueued or dropped.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Slot {
    /// The offer went through.
    Pass = 0,
    /// The offer was turned away.
    Stop = 1,
}

/// Two `u64` counters alone on a 64-byte cache line.
#[repr(C, align(64))]
#[derive(Debug, Default)]
pub(crate) struct PaddedPair {
    /// Indexed by [`Slot`].
    counts: [AtomicU64; 2],
}

/// A pass/stop pair of lifetime counters that many threads bump at
/// line rate. A single `AtomicU64` written by every thread is one
/// cache line bouncing between every core on every call, and a
/// read-only field sharing that line is invalidated just as often;
/// here each thread writes its own stripe and a read sums the
/// stripes, so the totals stay exact while the writes stop
/// contending. Each stripe that reaches a multiple of
/// [`METRICS_BATCH_SIZE`] sends the sink everything unsent so far,
/// and `flushed` records what it has been sent so
/// [`Self::flush`] drains only the residue.
#[derive(Debug, Default)]
pub(crate) struct StripedPair {
    /// Per-thread counts, see [`stripe_index`].
    stripes: [PaddedPair; STRIPES],
    /// Cumulative count already emitted to the sink, per [`Slot`].
    flushed: PaddedPair,
}

impl StripedPair {
    /// Count one event on `slot`, and every [`METRICS_BATCH_SIZE`]
    /// events of this stripe hand the sink everything not yet sent
    /// through [`Self::flush`], the one path that emits.
    #[inline]
    pub(crate) fn record(&self, slot: Slot, sink: &Arc<dyn MetricsSink>, metric: &'static str) {
        let next = self.stripes[stripe_index()].counts[slot as usize]
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        if next.is_multiple_of(METRICS_BATCH_SIZE) {
            self.flush(slot, sink, metric);
        }
    }

    /// Exact lifetime count on `slot`, summed over the stripes.
    pub(crate) fn total(&self, slot: Slot) -> u64 {
        self.stripes.iter().fold(0_u64, |acc, s| {
            acc.wrapping_add(s.counts[slot as usize].load(Ordering::Relaxed))
        })
    }

    /// Emit whatever `slot` has counted beyond what the sink has
    /// already been sent. Each emission claims the range
    /// `[prev, now)` by compare-and-swap on `flushed`, so two
    /// concurrent callers never send the same events, and a caller
    /// whose sum is already behind `flushed` sends nothing rather
    /// than a wrapped delta. Idempotent.
    pub(crate) fn flush(&self, slot: Slot, sink: &Arc<dyn MetricsSink>, metric: &'static str) {
        let now = self.total(slot);
        let flushed = &self.flushed.counts[slot as usize];
        let mut prev = flushed.load(Ordering::Relaxed);
        while now > prev {
            match flushed.compare_exchange_weak(prev, now, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => {
                    sink.inc_counter(metric, now - prev);
                    return;
                }
                Err(seen) => prev = seen,
            }
        }
    }
}

/// A value alone on its 64-byte cache line, so writes to it do not
/// invalidate the read-mostly fields declared beside it.
#[repr(C, align(64))]
#[derive(Debug, Default)]
pub(crate) struct Padded<T> {
    /// The wrapped value.
    pub(crate) value: T,
}
