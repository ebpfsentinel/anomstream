//! Unit tests of the hot-path primitives.

use core::num::{NonZeroU32, NonZeroU64};
use std::sync::Arc;

use anomstream_core::metrics::{MetricsSink, names};

use super::rate_cap::PaddedBucket;
use super::siphash::{siphash_u64, siphash13_u64};
use super::*;

#[test]
fn sampler_disabled_accepts_every_offer() {
    let s = UpdateSampler::new(0);
    for _ in 0..10 {
        assert!(s.accept_stride());
    }
    assert_eq!(s.accepted_total(), 10);
    assert_eq!(s.rejected_total(), 0);
}

#[test]
fn sampler_one_accepts_every_offer() {
    let s = UpdateSampler::new(1);
    for _ in 0..10 {
        assert!(s.accept_stride());
        assert!(s.accept_hash(0xdead_beef_cafe_babe));
    }
}

#[test]
fn sampler_stride_keeps_one_in_n() {
    let s = UpdateSampler::new(4);
    let mut accepted = 0_usize;
    for _ in 0..100 {
        if s.accept_stride() {
            accepted += 1;
        }
    }
    assert_eq!(accepted, 25);
    assert_eq!(s.accepted_total(), 25);
    assert_eq!(s.rejected_total(), 75);
}

#[test]
fn sampler_hash_deterministic_per_flow() {
    let s = UpdateSampler::new(4);
    // Same hash always decides the same way.
    let h = 0xdead_beef_cafe_babe_u64;
    let d1 = s.accept_hash(h);
    let d2 = s.accept_hash(h);
    assert_eq!(d1, d2);
}

#[test]
#[should_panic(expected = "capacity must be > 0")]
fn channel_zero_capacity_panics() {
    let _ = update_channel::<2>(0);
}

#[test]
#[should_panic(expected = "exceeds MAX_CHANNEL_CAPACITY")]
fn channel_oversize_capacity_panics() {
    let _ = update_channel::<2>(MAX_CHANNEL_CAPACITY + 1);
}

#[test]
fn try_update_channel_rejects_invalid_capacity() {
    assert!(try_update_channel::<2>(0).is_err());
    assert!(try_update_channel::<2>(MAX_CHANNEL_CAPACITY + 1).is_err());
    assert!(try_update_channel::<2>(MAX_CHANNEL_CAPACITY).is_ok());
    assert!(try_update_channel::<2>(1).is_ok());
}

#[test]
fn channel_try_enqueue_drops_on_full() {
    let (p, _c) = update_channel::<2>(2);
    assert!(p.try_enqueue([1.0, 2.0]));
    assert!(p.try_enqueue([3.0, 4.0]));
    assert!(!p.try_enqueue([5.0, 6.0]));
    assert_eq!(p.enqueued_total(), 2);
    assert_eq!(p.dropped_total(), 1);
}

#[test]
fn channel_try_drain_empties_queue() {
    let (p, c) = update_channel::<2>(8);
    let _ = p.try_enqueue([1.0, 2.0]);
    let _ = p.try_enqueue([3.0, 4.0]);
    let mut sink: Vec<[f64; 2]> = Vec::new();
    let (ing, err) = c.try_drain::<_, ()>(|pt| {
        sink.push(pt);
        Ok(())
    });
    assert_eq!(ing, 2);
    assert_eq!(err, 0);
    assert_eq!(sink.len(), 2);
}

#[test]
fn channel_producer_is_clone_multi_producer() {
    let (p1, c) = update_channel::<2>(8);
    let p2 = p1.clone();
    let _ = p1.try_enqueue([1.0, 2.0]);
    let _ = p2.try_enqueue([3.0, 4.0]);
    // Counters are shared across clones.
    assert_eq!(p1.enqueued_total(), 2);
    assert_eq!(p2.enqueued_total(), 2);
    let (ing, _) = c.try_drain::<_, ()>(|_| Ok(()));
    assert_eq!(ing, 2);
}

#[test]
fn channel_try_drain_counts_errors() {
    let (p, c) = update_channel::<2>(8);
    let _ = p.try_enqueue([1.0, 2.0]);
    let _ = p.try_enqueue([3.0, 4.0]);
    let (ing, err) =
        c.try_drain::<_, &'static str>(|pt| if pt[0] > 2.0 { Err("nope") } else { Ok(()) });
    assert_eq!(ing, 1);
    assert_eq!(err, 1);
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn end_to_end_hot_path_wires_sampler_producer_consumer() {
    use anomstream_core::ForestBuilder;

    let mut forest = ForestBuilder::<2>::new()
        .num_trees(50)
        .sample_size(64)
        .seed(2026)
        .build()
        .unwrap();

    let sampler = UpdateSampler::new(3);
    let (producer, consumer) = update_channel::<2>(16);

    // Simulated classifier hot-path.
    for i in 0..9_u64 {
        if sampler.accept_hash(i) {
            let _ = producer.try_enqueue([i as f64, (i * 2) as f64]);
        }
    }
    drop(producer);

    // Updater thread.
    let (ing, err) = consumer.try_drain(|p| forest.update(p));
    assert_eq!(err, 0);
    // 0, 3, 6 accepted by accept_hash(keep_every_n=3): 3 points.
    assert_eq!(ing, 3);
}

/// Counts every `inc_counter` call by metric name. Lets the
/// batching tests assert the sink saw exactly `actual /
/// METRICS_BATCH_SIZE` flushes, not one per hot-path call.
#[derive(Debug, Default)]
struct CountingSink {
    calls: std::sync::Mutex<std::collections::HashMap<String, u64>>,
    units: std::sync::Mutex<std::collections::HashMap<String, u64>>,
}

impl MetricsSink for CountingSink {
    fn inc_counter(&self, name: &str, by: u64) {
        *self
            .calls
            .lock()
            .unwrap()
            .entry(name.to_owned())
            .or_default() += 1;
        *self
            .units
            .lock()
            .unwrap()
            .entry(name.to_owned())
            .or_default() += by;
    }
    fn set_gauge(&self, _: &str, _: f64) {}
    fn observe_histogram(&self, _: &str, _: f64) {}
}

#[test]
fn striped_counts_stay_exact_across_threads_and_flushes() {
    // Eight writers on sixteen stripes, flushes racing the
    // writes: the totals are exact, and once the writers stop a
    // final flush leaves the sink holding exactly those totals,
    // never a double-sent batch or a wrapped residue.
    let sink = Arc::new(CountingSink::default());
    let s = Arc::new(UpdateSampler::new(3).with_metrics_sink(sink.clone()));
    let writers: Vec<_> = (0..8_u64)
        .map(|t| {
            let s = Arc::clone(&s);
            std::thread::spawn(move || {
                for i in 0..10_007_u64 {
                    let _ = s.accept_hash(i.wrapping_mul(31).wrapping_add(t));
                }
            })
        })
        .collect();
    for _ in 0..200 {
        s.flush_metrics();
    }
    for w in writers {
        w.join().unwrap();
    }
    s.flush_metrics();
    s.flush_metrics();
    assert_eq!(s.accepted_total() + s.rejected_total(), 8 * 10_007);
    let units = sink.units.lock().unwrap();
    assert_eq!(
        units[names::HOT_PATH_SAMPLER_ACCEPTED_TOTAL],
        s.accepted_total()
    );
    assert_eq!(
        units[names::HOT_PATH_SAMPLER_REJECTED_TOTAL],
        s.rejected_total()
    );
}

#[test]
fn sampler_metrics_emit_in_batches() {
    let sink = Arc::new(CountingSink::default());
    let s = UpdateSampler::new(0).with_metrics_sink(Arc::clone(&sink) as Arc<dyn MetricsSink>);
    // 200 ops, batch = 64 → expect 3 batched emissions
    // (at counts 64, 128, 192). Residue 8 stays in
    // accepted_total but not in sink until flush_metrics.
    for _ in 0..200 {
        assert!(s.accept_stride());
    }
    let calls = sink.calls.lock().unwrap();
    let units = sink.units.lock().unwrap();
    assert_eq!(
        *calls.get(names::HOT_PATH_SAMPLER_ACCEPTED_TOTAL).unwrap(),
        3,
        "expected 3 batched emissions, got {calls:?}"
    );
    assert_eq!(
        *units.get(names::HOT_PATH_SAMPLER_ACCEPTED_TOTAL).unwrap(),
        192
    );
    assert_eq!(s.accepted_total(), 200, "in-process counter must be exact");
    drop(calls);
    drop(units);
    // Flush drains the residue.
    s.flush_metrics();
    let units = sink.units.lock().unwrap();
    assert_eq!(
        *units.get(names::HOT_PATH_SAMPLER_ACCEPTED_TOTAL).unwrap(),
        200,
        "flush_metrics must drain the residue"
    );
}

#[test]
fn producer_metrics_emit_in_batches_and_flush_drains() {
    let sink = Arc::new(CountingSink::default());
    let (p, _c) = update_channel_with_sink::<2>(1024, Arc::clone(&sink) as Arc<dyn MetricsSink>);
    for _ in 0..130_u32 {
        assert!(p.try_enqueue([0.0, 0.0]));
    }
    let units_pre = sink
        .units
        .lock()
        .unwrap()
        .get(names::HOT_PATH_QUEUE_ENQUEUED_TOTAL)
        .copied()
        .unwrap_or(0);
    // 130 ops → 2 batched emissions (64, 128) → 128 units.
    assert_eq!(units_pre, 128);
    assert_eq!(p.enqueued_total(), 130);
    p.flush_metrics();
    let units_post = sink
        .units
        .lock()
        .unwrap()
        .get(names::HOT_PATH_QUEUE_ENQUEUED_TOTAL)
        .copied()
        .unwrap_or(0);
    assert_eq!(units_post, 130);
    // Idempotent flush.
    p.flush_metrics();
    let units_again = sink
        .units
        .lock()
        .unwrap()
        .get(names::HOT_PATH_QUEUE_ENQUEUED_TOTAL)
        .copied()
        .unwrap_or(0);
    assert_eq!(units_again, 130);
}

#[test]
fn prefix_cap_metrics_emit_in_batches() {
    let sink = Arc::new(CountingSink::default());
    let cap = PrefixRateCap::new(nz_u32(1_000), nz_u64(60_000))
        .with_metrics_sink(Arc::clone(&sink) as Arc<dyn MetricsSink>);
    for i in 0..200_u64 {
        assert!(cap.check_and_record(i, 0));
    }
    let units = sink
        .units
        .lock()
        .unwrap()
        .get(names::HOT_PATH_PREFIX_ADMITTED_TOTAL)
        .copied()
        .unwrap_or(0);
    assert_eq!(units, 192, "200 ops, batch 64 → 192 units pre-flush");
    cap.flush_metrics();
    let units_post = sink
        .units
        .lock()
        .unwrap()
        .get(names::HOT_PATH_PREFIX_ADMITTED_TOTAL)
        .copied()
        .unwrap_or(0);
    assert_eq!(units_post, 200);
}

#[test]
fn keyed_sampler_admission_differs_from_unkeyed() {
    // The unkeyed sampler admits h == 0 mod 4.
    let unkeyed = UpdateSampler::new(4);
    assert!(unkeyed.accept_hash(0));
    assert!(unkeyed.accept_hash(4));
    assert!(!unkeyed.accept_hash(1));
    assert!(!unkeyed.accept_hash(2));

    // A keyed sampler shifts the residue class: the same
    // hashes land on a different admission set. Use fixed seeds
    // so the assertion is deterministic - a randomly-keyed
    // sampler has a ~1/2^N chance of reproducing the unkeyed
    // decisions on N hashes, which would flake CI.
    let keyed = UpdateSampler::new_keyed_with_seeds(4, 0xdead_beef, 0xcafe_f00d);
    assert!(keyed.is_keyed());
    let diff_decision = (0..32_u64)
        .filter(|h| unkeyed.accept_hash(*h) != keyed.accept_hash(*h))
        .count();
    // The point of the assertion is only that the keyed sampler
    // is *not* the unkeyed one: under a PRF each hash diverges
    // with probability 1/2, so 32 agreements would be a 2^-32
    // event.
    assert!(
        diff_decision > 0,
        "keyed sampler accepted every hash exactly like unkeyed - mix ineffective"
    );

    // Smoke-check that the getrandom-seeded constructor builds a
    // keyed sampler too (entropy path, not admission semantics).
    assert!(
        UpdateSampler::new_keyed(4)
            .expect("getrandom works")
            .is_keyed()
    );
}

#[test]
fn new_keyed_with_seeds_reproducible() {
    // Same explicit seeds → same admission decisions across
    // independently-built samplers. Required for snapshot /
    // replay test fixtures and for restricted environments
    // that cannot call getrandom.
    let s1 = UpdateSampler::new_keyed_with_seeds(4, 0xdead_beef, 0xcafe_f00d);
    let s2 = UpdateSampler::new_keyed_with_seeds(4, 0xdead_beef, 0xcafe_f00d);
    for h in 0..32_u64 {
        assert_eq!(s1.accept_hash(h), s2.accept_hash(h));
    }
    assert!(s1.is_keyed());
}

#[test]
fn new_keyed_with_seeds_different_seeds_diverge() {
    // Distinct seed pairs must produce distinct admission
    // residue classes - the whole point of per-sampler
    // rotation against AML.T0020.
    let s_a = UpdateSampler::new_keyed_with_seeds(4, 0x1111, 0x2222);
    let s_b = UpdateSampler::new_keyed_with_seeds(4, 0x3333, 0x4444);
    let same = (0..32_u64)
        .filter(|h| s_a.accept_hash(*h) == s_b.accept_hash(*h))
        .count();
    // 32 hashes, 50% match probability per hash under random
    // mixes → P(all match) = 2⁻³² ≈ 2e-10. Test that flakes
    // would be observable across the universe's lifetime.
    assert!(
        same < 32,
        "two distinct seed pairs produced identical admission for all 32 probes"
    );
}

#[test]
fn siphash_matches_std_reference() {
    // `std`'s default hasher is SipHash-1-3 under the zero key;
    // the deprecated `SipHasher` is SipHash-2-4 under any key.
    // Together they pin the rounds, the constants and the key
    // schedule of the local implementation.
    use std::hash::Hasher;
    for m in [0_u64, 1, 0xdead_beef_cafe_babe, u64::MAX] {
        let mut h13 = std::hash::DefaultHasher::new();
        h13.write(&m.to_le_bytes());
        assert_eq!(siphash13_u64(0, 0, m), h13.finish());
        for (k0, k1) in [
            (0_u64, 0_u64),
            (0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908),
        ] {
            #[allow(deprecated)]
            let mut h24 = std::hash::SipHasher::new_with_keys(k0, k1);
            h24.write(&m.to_le_bytes());
            assert_eq!(siphash_u64::<2, 4>(k0, k1, m), h24.finish());
        }
    }
}

#[test]
fn zero_seed_is_still_a_keyed_sampler() {
    let s = UpdateSampler::new_keyed_with_seeds(4, 0, 0);
    assert!(s.is_keyed());
    let differs = (0..32_u64)
        .filter(|h| s.accept_hash(*h) != UpdateSampler::new(4).accept_hash(*h))
        .count();
    assert!(differs > 0);
}

#[test]
fn keyed_sampler_is_deterministic_within_sampler() {
    // Same flow hash must decide the same way every call on
    // the same sampler - baseline coverage per flow.
    let s = UpdateSampler::new_keyed(4).unwrap();
    let h = 0xdead_beef_cafe_babe_u64;
    let d1 = s.accept_hash(h);
    let d2 = s.accept_hash(h);
    let d3 = s.accept_hash(h);
    assert_eq!(d1, d2);
    assert_eq!(d2, d3);
}

fn nz_u32(n: u32) -> NonZeroU32 {
    NonZeroU32::new(n).expect("non-zero")
}

#[test]
fn prefix_cap_holds_its_window_on_a_clock_starting_at_zero() {
    // Millisecond zero is a real instant for a relative clock;
    // the window opened there must hold rather than reset on
    // every call.
    let cap = PrefixRateCap::new(nz_u32(2), nz_u64(1_000));
    assert!(cap.check_and_record(5, 0));
    assert!(cap.check_and_record(5, 0));
    assert!(!cap.check_and_record(5, 0));
    assert!(!cap.check_and_record(5, 999));
    assert!(cap.check_and_record(5, 1_000));
}

#[test]
fn keyed_prefix_cap_separates_prefixes_sharing_a_raw_bucket() {
    // Unkeyed, prefixes 0x100 apart share a bucket, so one of
    // them exhausts the other's window. Keyed, the bucket is
    // chosen by the PRF and those prefixes scatter.
    let unkeyed = PrefixRateCap::new(nz_u32(1), nz_u64(1_000));
    assert!(unkeyed.check_and_record(0x100, 1));
    assert!(!unkeyed.check_and_record(0x200, 1));

    let keyed = PrefixRateCap::new_keyed_with_seeds(nz_u32(1), nz_u64(1_000), 7, 11);
    assert!(keyed.is_keyed());
    let admitted = (1_u64..=32)
        .filter(|i| keyed.check_and_record(i << 8, 1))
        .count();
    assert!(
        admitted > 16,
        "only {admitted} of 32 raw-colliding prefixes admitted"
    );
    assert!(
        PrefixRateCap::new_keyed(nz_u32(1), nz_u64(1_000))
            .unwrap()
            .is_keyed()
    );
}

fn nz_u64(n: u64) -> NonZeroU64 {
    NonZeroU64::new(n).expect("non-zero")
}

#[test]
fn prefix_rate_cap_allows_up_to_cap() {
    let cap = PrefixRateCap::new(nz_u32(3), nz_u64(1_000));
    let prefix = 0x1234_5678_u64;
    let now = 1_000_u64;
    assert!(cap.check_and_record(prefix, now));
    assert!(cap.check_and_record(prefix, now));
    assert!(cap.check_and_record(prefix, now));
    // 4th call hits cap → rejected.
    assert!(!cap.check_and_record(prefix, now));
    assert_eq!(cap.admitted_total(), 3);
    assert_eq!(cap.capped_total(), 1);
}

#[test]
fn prefix_rate_cap_disabled_admits_all() {
    let cap = PrefixRateCap::disabled(nz_u64(1_000));
    for i in 0..100_u64 {
        assert!(cap.check_and_record(i, 0));
    }
    assert_eq!(cap.admitted_total(), 100);
    assert_eq!(cap.capped_total(), 0);
}

#[test]
fn prefix_rate_cap_resets_on_window_roll() {
    let cap = PrefixRateCap::new(nz_u32(2), nz_u64(1_000));
    let prefix = 0xabcd_u64;
    // Fill the cap inside one window.
    assert!(cap.check_and_record(prefix, 100));
    assert!(cap.check_and_record(prefix, 200));
    assert!(!cap.check_and_record(prefix, 300));
    // Advance past the window - next call resets and admits.
    assert!(cap.check_and_record(prefix, 1_500));
    assert_eq!(cap.admitted_total(), 3);
}

#[test]
fn prefix_cap_buckets_are_cache_line_padded() {
    // Compile-time invariant: each PaddedBucket is exactly
    // one 64-byte cache line. If this regresses (e.g. a new
    // field added without re-aligning), the bench
    // `check_and_record_contended_8threads` will surface the
    // false-sharing penalty before the bug ships.
    assert_eq!(core::mem::size_of::<PaddedBucket>(), 64);
    assert_eq!(core::mem::align_of::<PaddedBucket>(), 64);
    assert_eq!(
        core::mem::size_of::<[PaddedBucket; PrefixRateCap::BUCKETS]>(),
        16 * 1024,
        "bucket bank must be 16 KiB (256 × 64 B cache-line-padded)"
    );
}

#[test]
fn prefix_cap_distinct_buckets_concurrent_throughput() {
    // 8 threads hammer 8 distinct buckets so every write
    // lands on a different cache line; with cache-line padding
    // the test exercises the lock-free path with zero false
    // sharing. The point is correctness (admission counters
    // line up) not throughput - the bench
    // `check_and_record_contended_8threads` measures the
    // perf side.
    use std::sync::Arc;
    use std::thread;
    let cap = Arc::new(PrefixRateCap::new(nz_u32(1_000_000), nz_u64(60_000)));
    let n_threads = 8_u64;
    let n_per_thread = 50_000_u64;
    let handles: Vec<_> = (0..n_threads)
        .map(|t| {
            let cap = Arc::clone(&cap);
            thread::spawn(move || {
                // Each thread targets one distinct bucket via
                // a stride that lands on (t & 0xff).
                let prefix = u64::from(u8::try_from(t).unwrap());
                for _ in 0..n_per_thread {
                    assert!(cap.check_and_record(prefix, 0));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(cap.admitted_total(), n_threads * n_per_thread);
    assert_eq!(cap.capped_total(), 0);
}

#[test]
fn prefix_rate_cap_concurrent_rollover_holds_hard_cap() {
    // Every thread hammers the same prefix across many window
    // rollovers; after all joins, total admits per window
    // must equal `thread_count * windows_crossed` worth of
    // caps at most. The CAS-loop rollover path must not admit
    // more than `cap_per_window` per prefix-per-window even
    // under concurrent reset races.
    use std::sync::Arc;
    use std::thread;
    let cap = Arc::new(PrefixRateCap::new(nz_u32(4), nz_u64(100)));
    let threads: Vec<_> = (0..8_u64)
        .map(|t| {
            let cap = Arc::clone(&cap);
            thread::spawn(move || {
                for step in 0..2_000_u64 {
                    // `now_ms` advances 1 ms per step; every
                    // 100 steps the window rolls.
                    let now = step + t;
                    let _ = cap.check_and_record(0xdead_beef, now);
                }
            })
        })
        .collect();
    for h in threads {
        h.join().expect("thread join");
    }
    // Admitted count grows linearly with windows crossed, not
    // with thread count. The exact bound is fuzzy (rollover
    // races shift window boundaries) but admitted per window
    // must stay close to `cap_per_window = 4`. Over ~2000 ms
    // with a 100 ms window that is at most ~20 windows × 4 =
    // 80 admits. Allow 4× slack for timing jitter.
    let admitted = cap.admitted_total();
    assert!(
        admitted <= 320,
        "admit count {admitted} exceeds generous bound - race leaks"
    );
}
