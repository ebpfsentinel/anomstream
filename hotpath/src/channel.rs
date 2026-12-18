//! Bounded MPSC queue between the classifier threads and the updater thread.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use anomstream_core::error::{RcfError, RcfResult};
use anomstream_core::metrics::{MetricsSink, default_sink, names};

use crate::MAX_CHANNEL_CAPACITY;
use crate::counters::{Slot, StripedPair};

/// Producer end of the hot-path update queue. Multi-producer: clone
/// this handle per classifier thread. `try_enqueue` is non-blocking -
/// on queue full it returns `false` and increments `dropped_total`.
#[derive(Debug)]
#[non_exhaustive]
pub struct UpdateProducer<const D: usize> {
    /// Underlying bounded MPSC sender.
    tx: SyncSender<[f64; D]>,
    /// Capacity the channel was built with - surfaced for gauges.
    capacity: usize,
    /// Enqueued ([`Slot::Pass`]) and dropped-on-full
    /// ([`Slot::Stop`]) points, striped per thread and shared by
    /// every clone of this producer.
    counts: Arc<StripedPair>,
    /// Observability sink - shared with every clone of this
    /// producer so every classifier thread emits to the same
    /// endpoint. Emitted every [`crate::METRICS_BATCH_SIZE`] hot-path
    /// calls (in-process atomic counters stay bit-exact every
    /// call).
    metrics: Arc<dyn MetricsSink>,
}

impl<const D: usize> Clone for UpdateProducer<D> {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
            capacity: self.capacity,
            counts: Arc::clone(&self.counts),
            metrics: Arc::clone(&self.metrics),
        }
    }
}

impl<const D: usize> UpdateProducer<D> {
    /// Non-blocking enqueue. Returns `true` when the point landed in
    /// the queue, `false` when the queue was full (point dropped,
    /// `dropped_total` incremented).
    #[must_use]
    pub fn try_enqueue(&self, point: [f64; D]) -> bool {
        if self.tx.try_send(point).is_ok() {
            self.counts.record(
                Slot::Pass,
                &self.metrics,
                names::HOT_PATH_QUEUE_ENQUEUED_TOTAL,
            );
            true
        } else {
            self.counts.record(
                Slot::Stop,
                &self.metrics,
                names::HOT_PATH_QUEUE_DROPPED_TOTAL,
            );
            false
        }
    }

    /// Drain the residue (≤ [`crate::METRICS_BATCH_SIZE`] − 1 increments)
    /// that the batched [`Self::try_enqueue`] path has not yet
    /// emitted to the [`MetricsSink`]. Idempotent - call before
    /// shutdown / metrics export.
    pub fn flush_metrics(&self) {
        self.counts.flush(
            Slot::Pass,
            &self.metrics,
            names::HOT_PATH_QUEUE_ENQUEUED_TOTAL,
        );
        self.counts.flush(
            Slot::Stop,
            &self.metrics,
            names::HOT_PATH_QUEUE_DROPPED_TOTAL,
        );
    }

    /// Read-only handle to the installed sink.
    #[must_use]
    pub fn metrics_sink(&self) -> &Arc<dyn MetricsSink> {
        &self.metrics
    }

    /// Channel capacity as configured at [`update_channel`].
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Lifetime count of successfully enqueued points.
    #[must_use]
    pub fn enqueued_total(&self) -> u64 {
        self.counts.total(Slot::Pass)
    }

    /// Lifetime count of points dropped because the queue was full.
    /// Non-zero indicates classifier thread is producing faster than
    /// the updater thread is draining - raise alert / widen the
    /// channel / raise the sampler ratio.
    #[must_use]
    pub fn dropped_total(&self) -> u64 {
        self.counts.total(Slot::Stop)
    }
}

/// Consumer end of the hot-path update queue. Single-consumer: hand
/// this handle to the dedicated updater thread.
#[derive(Debug)]
#[non_exhaustive]
pub struct UpdateConsumer<const D: usize> {
    /// Underlying MPSC receiver.
    rx: Receiver<[f64; D]>,
}

impl<const D: usize> UpdateConsumer<D> {
    /// Drain every point currently queued into `sink`. Returns
    /// `(ingested, errors)` - number of successful sink calls and
    /// number of errored sink calls (typically forest reservoir
    /// errors). The method returns as soon as the queue is empty so
    /// the updater thread can back off or gauge throughput.
    pub fn try_drain<F, E>(&self, mut sink: F) -> (usize, usize)
    where
        F: FnMut([f64; D]) -> Result<(), E>,
    {
        let mut ingested = 0;
        let mut errors = 0;
        while let Ok(p) = self.rx.try_recv() {
            if sink(p).is_ok() {
                ingested += 1;
            } else {
                errors += 1;
            }
        }
        (ingested, errors)
    }

    /// Blocking-take of the next point. Returns `None` when every
    /// [`UpdateProducer`] has been dropped (clean shutdown).
    #[must_use]
    pub fn recv(&self) -> Option<[f64; D]> {
        self.rx.recv().ok()
    }
}

/// Build a bounded MPSC hot-path update channel with the requested
/// capacity. Returns `(producer, consumer)` - clone the producer per
/// classifier thread; hand the consumer to the dedicated updater
/// thread.
///
/// `capacity` is the in-flight queue depth; sizing it ~1 second's
/// worth of expected update rate keeps the updater thread busy
/// without unbounded backpressure under micro-bursts. Drop events
/// (observable via [`UpdateProducer::dropped_total`]) are the ops
/// signal the channel needs widening.
///
/// # Panics
///
/// Panics when `capacity == 0` (would silently drop every offer)
/// or when `capacity > MAX_CHANNEL_CAPACITY` (caller-controlled
/// OOM at construction). Use [`try_update_channel`] for the
/// non-panicking variant that surfaces the same condition as a
/// recoverable [`RcfError`].
#[must_use]
#[allow(clippy::panic, clippy::missing_panics_doc)]
pub fn update_channel<const D: usize>(capacity: usize) -> (UpdateProducer<D>, UpdateConsumer<D>) {
    // Documented panic - callers wanting a `Result` use
    // `try_update_channel` instead.
    try_update_channel(capacity).unwrap_or_else(|e| panic!("update_channel: {e}"))
}

/// Same as [`update_channel`] but with a caller-supplied metrics
/// sink. Every clone of the returned producer shares the same
/// sink.
///
/// # Panics
///
/// Same conditions as [`update_channel`].
#[must_use]
#[allow(clippy::panic, clippy::missing_panics_doc)]
pub fn update_channel_with_sink<const D: usize>(
    capacity: usize,
    sink: Arc<dyn MetricsSink>,
) -> (UpdateProducer<D>, UpdateConsumer<D>) {
    try_update_channel_with_sink(capacity, sink)
        .unwrap_or_else(|e| panic!("update_channel_with_sink: {e}"))
}

/// Fallible variant of [`update_channel`] - returns
/// [`RcfError::InvalidConfig`] instead of panicking when
/// `capacity` is `0` or above [`MAX_CHANNEL_CAPACITY`].
///
/// # Errors
///
/// Returns [`RcfError::InvalidConfig`] when `capacity == 0` or
/// `capacity > MAX_CHANNEL_CAPACITY`.
pub fn try_update_channel<const D: usize>(
    capacity: usize,
) -> RcfResult<(UpdateProducer<D>, UpdateConsumer<D>)> {
    try_update_channel_with_sink(capacity, default_sink())
}

/// Fallible variant of [`update_channel_with_sink`].
///
/// # Errors
///
/// Same as [`try_update_channel`].
pub fn try_update_channel_with_sink<const D: usize>(
    capacity: usize,
    sink: Arc<dyn MetricsSink>,
) -> RcfResult<(UpdateProducer<D>, UpdateConsumer<D>)> {
    if capacity == 0 {
        return Err(RcfError::InvalidConfig(
            "update_channel: capacity must be > 0 (zero capacity drops every offer)".into(),
        ));
    }
    if capacity > MAX_CHANNEL_CAPACITY {
        return Err(RcfError::InvalidConfig(
            format!(
                "update_channel: capacity {capacity} exceeds MAX_CHANNEL_CAPACITY {MAX_CHANNEL_CAPACITY} (caller-controlled OOM guard)"
            )
            .into(),
        ));
    }
    let (tx, rx) = sync_channel::<[f64; D]>(capacity);
    Ok((
        UpdateProducer {
            tx,
            capacity,
            counts: Arc::new(StripedPair::default()),
            metrics: sink,
        },
        UpdateConsumer { rx },
    ))
}
