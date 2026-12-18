//! When an ensemble walk is worth a rayon fan-out.

/// Work-units (`num_trees × D`) from which a per-tree rayon fan-out
/// beats the serial walk, for every read walk but codisp and for
/// delete. The insert walk reads its own constant,
/// [`UPDATE_FANOUT_MIN_WORK`].
///
/// One threshold rather than one per walk, because a streaming caller
/// runs an update then a read on every event, and a serial walk
/// followed by a parallel one is the worst arm of all: the serial walk
/// gives the rayon workers time to park, and the parallel one pays to
/// wake them on every call. Measured on the crate's `forest_stream`
/// and `forest_delete` benches with each arm forced (20 cores,
/// `performance` profile; medians, µs, all serial / all rayon /
/// update serial with the read on rayon):
///
/// | `trees × D` | shape | update + score | update + attribution | update + delete |
/// |---|---|---|---|---|
/// | 400 | (100, 256, 4) | **32.5** / 40.9 / 65.2 | **35.1** / 65.2 / 66.7 | 144.8 / **81.4** / 151.4 |
/// | 800 | (50, 128, 16) | **18.3** / 38.4 / 42.2 | **33.6** / 61.0 / 51.7 | 67.7 / **60.3** / 117.9 |
/// | 1400 | (100, 256, 14) | 50.7 / **46.6** / 94.4 | **76.7** / 81.6 / 105.1 | - |
/// | 1600 | (100, 256, 16) | 51.4 / **47.8** / 95.3 | 79.3 / **63.9** / 105.2 | 198.0 / **95.3** / 224.1 |
/// | 2100 | (150, 256, 14) | 79.1 / **56.3** / 120.9 | 119.4 / **72.7** / 135.9 | - |
/// | 3200 | (200, 256, 16) | 111.3 / **61.9** / 155.3 | 173.5 / **115.5** / 187.8 | 400.6 / **149.7** / 457.3 |
/// | 6400 | (100, 256, 64) | 194.3 / **106.8** / 288.6 | 373.2 / **197.7** / 348.1 | - |
///
/// The mixed column never wins, which is what rules out a threshold per
/// walk. The update-then-score crossover lies between 800 and 1400;
/// `1024` is a choice inside that gap rather than a measured optimum,
/// and puts attribution at 1400 on the arm 6 % slower there.
///
/// The price is paid by a caller that only updates: a bare
/// `forest_update` loop parks no worker between calls and stays serial
/// up to ~3200 units (15.7 µs serial against 35.1 µs on rayon at 1600),
/// so warming a forest in that band costs about twice what a serial
/// insert would. That is a one-off per forest; the update-then-read
/// loop is what runs for its whole life.
///
/// Only per-tree fan-out is gated - batch entry points (`score_many`,
/// `attribution_many`, `score_codisp_stateless_many`) parallelise
/// across *points*, where each task is a whole ensemble walk and the
/// fan-out always pays.
#[cfg(feature = "parallel")]
pub(super) const PARALLEL_FANOUT_MIN_WORK: usize = 1024;

/// Work-units (`num_trees × D`) from which the insert walk of an
/// update fans out over rayon.
///
/// A constant of its own, so the update gate can move without
/// touching the read walks, but held equal to
/// [`PARALLEL_FANOUT_MIN_WORK`] by the measurements in that table. A
/// loop that only updates stays cheaper serially up to ~3200 units,
/// yet an update that stays serial while the read that follows it
/// fans out is the mixed arm, the slowest column on every row: at
/// 1600 units it costs about twice either pure arm. Raising this
/// value alone would move the streaming detector, which scores then
/// updates on every event, onto that arm for every ensemble between
/// the two thresholds.
///
/// To be re-measured: the table predates the insert walk reclaiming
/// slots in place on the serial arm, and it does not time a
/// score-then-update loop under a raised update gate with the read
/// gate raised alongside it.
#[cfg(feature = "parallel")]
pub(super) const UPDATE_FANOUT_MIN_WORK: usize = PARALLEL_FANOUT_MIN_WORK;

/// Tree count from which a codisp walk fans out, whatever `D`.
///
/// Codisp work does not scale with `D`: the stateless walk follows
/// stored cuts root-to-leaf and the probe walk climbs leaf-to-root
/// over masses, neither touching more than one coordinate per node
/// (serial `(100, 256, D)` costs 7.1 µs at `D = 4` and 13.0 µs at
/// `D = 64`). Its documented use is a frozen baseline scored without
/// updates in between, so it is calibrated on a bare
/// `codisp_stateless/single_probe` loop (µs, serial / rayon):
///
/// | trees | serial | rayon |
/// |---|---|---|
/// | 50 | **4.3** | 16.6 |
/// | 100 | **11.7** | 22.7 |
/// | 200 | 30.2 | **29.1** |
/// | 400 | 85.6 | **41.0** |
///
/// The probe-based walk takes the same gate because its cost is the
/// same depth-bound climb, inferred rather than timed on its own.
#[cfg(feature = "parallel")]
pub(super) const CODISP_FANOUT_MIN_TREES: usize = 200;

/// Whether a per-tree rayon fan-out over `num_trees` trees of `D`
/// dimensions is expected to beat the serial walk.
///
/// See [`PARALLEL_FANOUT_MIN_WORK`] for the calibration.
#[cfg(feature = "parallel")]
#[inline]
pub(super) fn fan_out_pays(num_trees: usize, d: usize) -> bool {
    num_trees.saturating_mul(d) >= PARALLEL_FANOUT_MIN_WORK
}

/// Whether the insert walk of an update over `num_trees` trees of `D`
/// dimensions is expected to beat the serial walk when fanned out.
///
/// See [`UPDATE_FANOUT_MIN_WORK`] for the calibration.
#[cfg(feature = "parallel")]
#[inline]
pub(super) fn update_fan_out_pays(num_trees: usize, d: usize) -> bool {
    num_trees.saturating_mul(d) >= UPDATE_FANOUT_MIN_WORK
}

/// Whether a per-tree rayon fan-out of a codisp walk over `num_trees`
/// trees is expected to beat the serial walk.
///
/// See [`CODISP_FANOUT_MIN_TREES`] for the calibration.
#[cfg(feature = "parallel")]
#[inline]
pub(super) fn codisp_fan_out_pays(num_trees: usize) -> bool {
    num_trees >= CODISP_FANOUT_MIN_TREES
}
