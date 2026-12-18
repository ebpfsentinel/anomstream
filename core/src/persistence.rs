//! Optional persistence helpers for [`crate::RandomCutForest`] and
//! [`crate::ThresholdedForest`].
//!
//! Gated behind the `serde` cargo feature. Four flavours are
//! exposed:
//!
//! - **Binary bytes** (`to_bytes` / `from_bytes`, gated on `postcard`):
//!   a compact `postcard` payload prefixed with a 4-byte
//!   little-endian version field. Use this for on-disk snapshots or
//!   to ship forests over a network socket. (`postcard` replaced
//!   `bincode` in persistence format v2 after the `bincode` crate
//!   was marked unmaintained by `RustSec` in 2025.)
//! - **JSON text** (`to_json` / `from_json`, gated on `serde_json`):
//!   a human-readable text encoding wrapping the same versioned
//!   envelope. Useful for debugging or for callers who already pipe
//!   JSON elsewhere.
//! - **Atomic file path** (`to_path` / `from_path`, gated on
//!   `postcard + std`): write-tmp-then-rename + `fsync` so a crash or
//!   power-loss mid-save cannot corrupt the snapshot on disk. Pair
//!   with periodic checkpointing for **warm reload** - the detector
//!   resumes exactly where it left off across restarts.
//! - **JSON file path** (`to_json_path` / `from_json_path`, gated on
//!   `serde_json + std`): same atomic write discipline, human-readable
//!   payload.
//!
//! The version prefix lives **outside** the serialised payload so a
//! version skew is detected before any third-party deserialiser runs
//! against arbitrary bytes - a defence against malformed
//! payload-driven panics.
//!
//! Both encodings preserve the per-point dimensionality `D` at the
//! type level - callers must deserialise into a type with the same
//! compile-time `D` that produced the payload.
//!
//! # Security
//!
//! These deserialisers are designed for **trusted checkpoints**:
//! payloads produced by an earlier process you control, stored on
//! a filesystem you control, and reloaded at warm-restart time. The
//! `postcard` and `serde_json` decoders accept any well-formed
//! payload that matches the schema - they perform no integrity check
//! beyond the 4-byte version prefix and have no built-in cap on
//! recursion depth, so a deliberately malformed payload could in
//! principle drive an out-of-memory or stack-overflow condition.
//!
//! The current [`RandomCutForest`] / [`ThresholdedForest`] schema is
//! arena-backed (flat `Vec<InternalData>` / `Vec<BoundingBox>` /
//! `Vec<LeafData>`, no recursive type nesting) so the recursion-depth attack surface is
//! limited in practice - but pretending the format is hostile-input-
//! safe would be wrong. Defence-in-depth measures shipped here:
//!
//! - [`MAX_DESERIALIZE_BYTES`] / [`MAX_JSON_BYTES`] caps reject
//!   absurdly large payloads up front (configurable per call via the
//!   `*_with_max_size` variants).
//! - The 4-byte version prefix is checked **before** any third-party
//!   decoder runs against the bytes.
//! - All deserialisers return a typed error rather than panicking
//!   on truncated, mismatched, or malformed input.
//! - A decoded forest is admitted only once its structure checks
//!   out: arenas sized to their capacity, free lists naming exactly
//!   the empty slots, every live node reached once from the root
//!   with each child naming its parent back, masses adding up,
//!   finite cuts and boxes, a reverse index agreeing with the
//!   leaves, and refcounts equal to the number of trees sampling
//!   each point. A payload that decodes but could never have been
//!   produced by this library is refused with
//!   [`DeserializationFailed`](crate::RcfError::DeserializationFailed)
//!   instead of panicking or looping on the first score.
//!
//! For checkpoints sourced from outside the process boundary
//! (network sync, multi-tenant restore endpoints, partner-supplied
//! state), pair these helpers with an out-of-band integrity check
//! (HMAC, signature, or transport-level TLS+auth) before calling
//! `from_bytes` / `from_path` / `from_json` / `from_json_path`. Do
//! **not** feed unauthenticated bytes from a hostile source.

#[cfg(any(feature = "postcard", feature = "serde_json"))]
use alloc::format;
#[cfg(feature = "serde_json")]
use alloc::string::String;
#[cfg(any(feature = "postcard", feature = "serde_json"))]
use alloc::string::ToString;
#[cfg(feature = "postcard")]
use alloc::vec::Vec;

#[cfg(any(feature = "postcard", feature = "serde_json"))]
use crate::error::{RcfError, RcfResult};
use crate::forest::RandomCutForest;
#[cfg(feature = "serde")]
use crate::thresholded::ThresholdedForest;

/// High bit set in the version prefix when the crate is built with the
/// `packed-cut` feature. A packed-cut build narrows the on-disk `Cut`
/// representation (`u8` dim + `f32` value) so its payload is wire-
/// incompatible with a default build; flipping this bit makes either
/// build reject the other's snapshot with
/// [`IncompatibleVersion`](crate::RcfError::IncompatibleVersion)
/// instead of silently misparsing the narrowed cut bytes.
pub const PACKED_CUT_VERSION_FLAG: u32 = 0x8000_0000;

/// Compile-time version offset - `PACKED_CUT_VERSION_FLAG` under
/// `packed-cut`, otherwise `0`.
#[cfg(feature = "packed-cut")]
const PACKED_CUT_OFFSET: u32 = PACKED_CUT_VERSION_FLAG;
/// Compile-time version offset - `0` for the default `f64` cut layout.
#[cfg(not(feature = "packed-cut"))]
const PACKED_CUT_OFFSET: u32 = 0;

/// Persistence format version for [`RandomCutForest`]. Bump on any
/// breaking layout change. Version `5` stores an internal node as a
/// compact record plus a bounding box in a parallel array, marks an
/// unused slot in the record itself and holds masses and point
/// indices on 32 bits; a version `4` payload is refused with
/// [`RcfError::IncompatibleVersion`]. Version `4` split the `NodeStore` arenas
/// into typed `InternalData` / `LeafData` records (saves ~90 % on
/// leaf-arena memory at `D = 16`); version `3` added the per-point
/// timestamp side-map used by [`RandomCutForest::update_at`] /
/// [`RandomCutForest::delete_before`]; version `2` was the first
/// `postcard` payload after `RustSec` flagged `bincode` as
/// unmaintained; version `1` was the original `bincode 2` payload.
///
/// Under the `packed-cut` feature [`PACKED_CUT_VERSION_FLAG`] is OR-ed
/// in so packed and default snapshots cannot be cross-loaded.
pub const PERSISTENCE_VERSION: u32 = 5 | PACKED_CUT_OFFSET;

/// Persistence format version for [`ThresholdedForest`]. Distinct
/// from [`PERSISTENCE_VERSION`] because the threshold envelope carries
/// additional state (EMA stats, threshold config) that evolves on its
/// own cadence. Version `4` inherits the forest's typed-arena bump.
/// Version `5` adds the anomaly-learning policy to the threshold
/// config and the withheld-run counter to the detector state, and
/// carries the forest's version `5` node layout.
///
/// Carries [`PACKED_CUT_VERSION_FLAG`] under `packed-cut` for the same
/// cross-load guard as [`PERSISTENCE_VERSION`].
pub const THRESHOLDED_PERSISTENCE_VERSION: u32 = 5 | PACKED_CUT_OFFSET;

/// Number of bytes reserved for the version prefix.
pub const VERSION_PREFIX_BYTES: usize = 4;

/// Default upper bound on `postcard` payload size accepted by
/// `RandomCutForest::from_bytes` / `ThresholdedForest::from_bytes`.
/// Sized for a typical `D` ≤ 64, `num_trees` ≤ 1000, `sample_size` ≤ 2048
/// deployment with comfortable headroom; larger workloads (high-`D`
/// detectors with extensive arenas) call the
/// `RandomCutForest::from_bytes_with_max_size` /
/// `ThresholdedForest::from_bytes_with_max_size` variants and pass
/// an explicit cap.
pub const MAX_DESERIALIZE_BYTES: usize = 256 * 1024 * 1024;

/// Default upper bound on `serde_json` payload size accepted by
/// `RandomCutForest::from_json` / `ThresholdedForest::from_json`
/// (both behind the `serde_json` feature, hence no link here).
/// JSON encodings are roughly 4× the binary equivalent (utf-8 floats,
/// field-name overhead) so the cap is correspondingly larger.
pub const MAX_JSON_BYTES: usize = 1024 * 1024 * 1024;

/// Reject payloads above the supplied byte cap before handing the
/// bytes to a third-party decoder.
#[cfg(any(feature = "postcard", feature = "serde_json"))]
fn enforce_size_cap(len: usize, max: usize, kind: &'static str) -> RcfResult<()> {
    if len > max {
        return Err(RcfError::DeserializationFailed(format!(
            "{kind} payload {len} byte(s) exceeds cap {max} (caller-controlled OOM guard) - \
             use the `*_with_max_size` variant to opt into a larger bound"
        )));
    }
    Ok(())
}

/// Decode the first four bytes of `bytes` as the persistence version.
///
/// # Errors
///
/// Returns [`RcfError::DeserializationFailed`] when `bytes` is shorter
/// than [`VERSION_PREFIX_BYTES`].
#[cfg(feature = "postcard")]
fn read_version_prefix(bytes: &[u8]) -> RcfResult<u32> {
    if bytes.len() < VERSION_PREFIX_BYTES {
        return Err(RcfError::DeserializationFailed(format!(
            "payload too short: {} byte(s), need at least {VERSION_PREFIX_BYTES}",
            bytes.len()
        )));
    }
    let mut v = [0_u8; VERSION_PREFIX_BYTES];
    v.copy_from_slice(&bytes[..VERSION_PREFIX_BYTES]);
    Ok(u32::from_le_bytes(v))
}

/// Path helpers for atomic write-tmp-rename persistence.
///
/// The tmp file sits beside the caller-supplied path so it lives in
/// the same filesystem - rename is only atomic within a single
/// filesystem. Its name carries the process id and a per-process
/// sequence number and it is opened with `create_new`, so two
/// writers never share a tmp file and a pre-planted file or symlink
/// at that name is refused rather than followed. On unix it is
/// created `0600`, since a snapshot holds the points it was trained
/// on. The file is `fsync`'d before the rename and the directory
/// after it, so a power loss can leave either the previous snapshot
/// or the new one, never a partial file or a lost rename.
#[cfg(all(feature = "std", any(feature = "postcard", feature = "serde_json")))]
mod atomic {
    use std::ffi::OsString;
    use std::fs::{File, OpenOptions, remove_file, rename};
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::error::{RcfError, RcfResult};

    /// Compute a temporary path for one atomic write, distinct from
    /// every other write this process makes.
    fn tmp_path(path: &Path) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let mut s: OsString = path.as_os_str().to_owned();
        s.push(format!(".{}.{seq}.tmp", std::process::id()));
        PathBuf::from(s)
    }

    /// Open `tmp` for writing, refusing an existing file and, on
    /// unix, granting the owner alone read and write.
    fn create_tmp(tmp: &Path) -> std::io::Result<File> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        options.open(tmp)
    }

    /// `fsync` the directory holding `path`, which is what makes a
    /// completed rename survive a power loss. Unix only: elsewhere a
    /// directory cannot be opened as a file.
    #[cfg(unix)]
    fn sync_parent(path: &Path) -> std::io::Result<()> {
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        File::open(parent)?.sync_all()
    }

    /// Write `bytes` to `path` atomically: tmp file first, fsync,
    /// rename onto the target, fsync the directory. The tmp file is
    /// removed when any step before the rename fails.
    pub(super) fn write_atomic(path: &Path, bytes: &[u8]) -> RcfResult<()> {
        let tmp = tmp_path(path);
        let mut f = create_tmp(&tmp)
            .map_err(|e| RcfError::SerializationFailed(format!("create {}: {e}", tmp.display())))?;
        let written = f
            .write_all(bytes)
            .map_err(|e| RcfError::SerializationFailed(format!("write {}: {e}", tmp.display())))
            .and_then(|()| {
                f.sync_all().map_err(|e| {
                    RcfError::SerializationFailed(format!("fsync {}: {e}", tmp.display()))
                })
            });
        drop(f);
        let renamed = written.and_then(|()| {
            rename(&tmp, path).map_err(|e| {
                RcfError::SerializationFailed(format!(
                    "rename {} -> {}: {e}",
                    tmp.display(),
                    path.display()
                ))
            })
        });
        if renamed.is_err() {
            let _ = remove_file(&tmp);
        }
        renamed?;
        #[cfg(unix)]
        sync_parent(path).map_err(|e| {
            RcfError::SerializationFailed(format!("fsync directory of {}: {e}", path.display()))
        })?;
        Ok(())
    }

    /// Read the full byte content of `path`, refusing anything
    /// longer than `max` bytes before it is held in memory: the
    /// length on disk is checked first, and the read itself stops at
    /// `max + 1` bytes so a file that grows between the two still
    /// cannot push the allocation past the cap.
    pub(super) fn read_capped(path: &Path, max: usize, kind: &'static str) -> RcfResult<Vec<u8>> {
        use std::io::Read;
        let read_err = |e: std::io::Error| {
            RcfError::DeserializationFailed(format!("read {}: {e}", path.display()))
        };
        let file = File::open(path).map_err(read_err)?;
        let on_disk = file.metadata().map_err(read_err)?.len();
        let on_disk = usize::try_from(on_disk).unwrap_or(usize::MAX);
        super::enforce_size_cap(on_disk, max, kind)?;
        let limit = u64::try_from(max).unwrap_or(u64::MAX).saturating_add(1);
        let mut bytes = Vec::with_capacity(on_disk);
        file.take(limit).read_to_end(&mut bytes).map_err(read_err)?;
        super::enforce_size_cap(bytes.len(), max, kind)?;
        Ok(bytes)
    }

    /// Text counterpart of [`read_capped`]: same bound, then UTF-8
    /// validation.
    #[cfg(feature = "serde_json")]
    pub(super) fn read_capped_string(
        path: &Path,
        max: usize,
        kind: &'static str,
    ) -> RcfResult<String> {
        String::from_utf8(read_capped(path, max, kind)?)
            .map_err(|e| RcfError::DeserializationFailed(format!("read {}: {e}", path.display())))
    }
}

impl<const D: usize> RandomCutForest<D> {
    /// Serialise the forest into a versioned binary blob.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::SerializationFailed`] when the underlying
    /// `postcard` encoder rejects the payload.
    #[cfg(feature = "postcard")]
    pub fn to_bytes(&self) -> RcfResult<Vec<u8>> {
        let mut out = Vec::with_capacity(VERSION_PREFIX_BYTES + 4096);
        out.extend_from_slice(&PERSISTENCE_VERSION.to_le_bytes());
        let payload = postcard::to_allocvec(self)
            .map_err(|e| RcfError::SerializationFailed(e.to_string()))?;
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Reload a forest previously produced by [`to_bytes`](Self::to_bytes).
    ///
    /// # Errors
    ///
    /// - [`RcfError::DeserializationFailed`] when the byte slice is
    ///   too short to hold the version prefix, longer than
    ///   [`MAX_DESERIALIZE_BYTES`], or the `postcard` payload is
    ///   malformed.
    /// - [`RcfError::IncompatibleVersion`] when the embedded version
    ///   does not match [`PERSISTENCE_VERSION`].
    ///
    /// # Security
    ///
    /// Designed for trusted checkpoints - see the module-level
    /// `# Security` section. The size cap defends against a
    /// caller-controlled OOM at decode time; the version prefix
    /// rejects schema drift before the third-party decoder runs.
    /// Pair with an out-of-band integrity check (HMAC / signature /
    /// authenticated transport) when bytes originate outside the
    /// process trust boundary. Use
    /// [`Self::from_bytes_with_max_size`] when the deployment's
    /// expected payload exceeds [`MAX_DESERIALIZE_BYTES`].
    #[cfg(feature = "postcard")]
    pub fn from_bytes(bytes: &[u8]) -> RcfResult<Self> {
        Self::from_bytes_with_max_size(bytes, MAX_DESERIALIZE_BYTES)
    }

    /// Variant of [`Self::from_bytes`] that accepts a caller-supplied
    /// byte-length cap. Use when a high-D / large-arena deployment's
    /// snapshot legitimately exceeds [`MAX_DESERIALIZE_BYTES`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::from_bytes`] but the size check uses `max`
    /// instead of [`MAX_DESERIALIZE_BYTES`].
    ///
    /// # Security
    ///
    /// Same trust model as [`Self::from_bytes`]. Setting `max` very
    /// large (close to `usize::MAX`) effectively disables the OOM
    /// guard - only do this on payloads that have already passed an
    /// out-of-band integrity check.
    #[cfg(feature = "postcard")]
    pub fn from_bytes_with_max_size(bytes: &[u8], max: usize) -> RcfResult<Self> {
        enforce_size_cap(bytes.len(), max, "RandomCutForest postcard")?;
        let version = read_version_prefix(bytes)?;
        if version != PERSISTENCE_VERSION {
            return Err(RcfError::IncompatibleVersion {
                found: version,
                expected: PERSISTENCE_VERSION,
            });
        }
        let forest: Self = postcard::from_bytes(&bytes[VERSION_PREFIX_BYTES..])
            .map_err(|e| RcfError::DeserializationFailed(e.to_string()))?;
        Ok(forest)
    }

    /// Atomically serialise the forest to `path` using the binary
    /// encoding. Writes a tmp file beside `path` (`create_new`, `0600`
    /// on unix), `fsync`s it, renames it onto `path` and `fsync`s the
    /// directory - a mid-write crash leaves the previous snapshot
    /// intact.
    ///
    /// # Errors
    ///
    /// - [`RcfError::SerializationFailed`] for any filesystem or
    ///   encoder failure.
    #[cfg(all(feature = "postcard", feature = "std"))]
    pub fn to_path(&self, path: impl AsRef<std::path::Path>) -> RcfResult<()> {
        let bytes = self.to_bytes()?;
        atomic::write_atomic(path.as_ref(), &bytes)
    }

    /// Reload a forest from `path` using the binary encoding.
    ///
    /// # Errors
    ///
    /// - [`RcfError::DeserializationFailed`] when the file cannot be
    ///   read, exceeds [`MAX_DESERIALIZE_BYTES`], or the payload is
    ///   malformed.
    /// - [`RcfError::IncompatibleVersion`] when the embedded version
    ///   does not match [`PERSISTENCE_VERSION`].
    ///
    /// # Security
    ///
    /// Inherits the trust model of [`Self::from_bytes`] - designed
    /// for filesystem checkpoints written by a process the caller
    /// controls. Hostile bytes on the path require an out-of-band
    /// integrity check (HMAC / signature) before this call.
    #[cfg(all(feature = "postcard", feature = "std"))]
    pub fn from_path(path: impl AsRef<std::path::Path>) -> RcfResult<Self> {
        let bytes = atomic::read_capped(
            path.as_ref(),
            MAX_DESERIALIZE_BYTES,
            "RandomCutForest postcard file",
        )?;
        Self::from_bytes(&bytes)
    }

    /// Serialise the forest as JSON. The version field lives at
    /// `"version"` alongside the payload at `"forest"`.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::SerializationFailed`] when `serde_json`
    /// rejects the payload.
    #[cfg(feature = "serde_json")]
    pub fn to_json(&self) -> RcfResult<String> {
        let envelope = JsonEnvelope {
            version: PERSISTENCE_VERSION,
            forest: self,
        };
        serde_json::to_string(&envelope).map_err(|e| RcfError::SerializationFailed(e.to_string()))
    }

    /// Reload a forest from JSON produced by [`to_json`](Self::to_json).
    ///
    /// # Errors
    ///
    /// - [`RcfError::DeserializationFailed`] when the JSON is
    ///   malformed or longer than [`MAX_JSON_BYTES`].
    /// - [`RcfError::IncompatibleVersion`] when the embedded version
    ///   does not match [`PERSISTENCE_VERSION`].
    ///
    /// # Security
    ///
    /// See module-level `# Security` notes. Use
    /// [`Self::from_json_with_max_size`] for legitimate payloads
    /// above [`MAX_JSON_BYTES`].
    #[cfg(feature = "serde_json")]
    pub fn from_json(json: &str) -> RcfResult<Self> {
        Self::from_json_with_max_size(json, MAX_JSON_BYTES)
    }

    /// Variant of [`Self::from_json`] with a caller-supplied
    /// byte-length cap.
    ///
    /// # Errors
    ///
    /// Same as [`Self::from_json`] with `max` replacing
    /// [`MAX_JSON_BYTES`].
    ///
    /// # Security
    ///
    /// See module-level `# Security` notes.
    #[cfg(feature = "serde_json")]
    pub fn from_json_with_max_size(json: &str, max: usize) -> RcfResult<Self> {
        enforce_size_cap(json.len(), max, "RandomCutForest JSON")?;
        let envelope: JsonEnvelopeOwned<D> = serde_json::from_str(json)
            .map_err(|e| RcfError::DeserializationFailed(e.to_string()))?;
        if envelope.version != PERSISTENCE_VERSION {
            return Err(RcfError::IncompatibleVersion {
                found: envelope.version,
                expected: PERSISTENCE_VERSION,
            });
        }
        Ok(envelope.forest)
    }

    /// Atomically write the forest as JSON to `path`. Same atomic
    /// write discipline as [`to_path`](Self::to_path).
    ///
    /// # Errors
    ///
    /// - [`RcfError::SerializationFailed`] for any filesystem or
    ///   encoder failure.
    #[cfg(all(feature = "serde_json", feature = "std"))]
    pub fn to_json_path(&self, path: impl AsRef<std::path::Path>) -> RcfResult<()> {
        let json = self.to_json()?;
        atomic::write_atomic(path.as_ref(), json.as_bytes())
    }

    /// Reload a forest from a JSON file at `path`.
    ///
    /// # Errors
    ///
    /// - [`RcfError::DeserializationFailed`] when the file cannot be
    ///   read, exceeds [`MAX_JSON_BYTES`], or the JSON is malformed.
    /// - [`RcfError::IncompatibleVersion`] when the embedded version
    ///   does not match [`PERSISTENCE_VERSION`].
    ///
    /// # Security
    ///
    /// Inherits the trust model of [`Self::from_json`].
    #[cfg(all(feature = "serde_json", feature = "std"))]
    pub fn from_json_path(path: impl AsRef<std::path::Path>) -> RcfResult<Self> {
        let json =
            atomic::read_capped_string(path.as_ref(), MAX_JSON_BYTES, "RandomCutForest JSON file")?;
        Self::from_json(&json)
    }
}

impl<const D: usize> ThresholdedForest<D> {
    /// Serialise the thresholded detector into a versioned binary blob.
    ///
    /// The payload carries the underlying forest, the threshold
    /// configuration, and the EMA statistics - enough for a receiver
    /// to resume scoring and emitting graded verdicts without a
    /// warmup gap.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::SerializationFailed`] when the underlying
    /// `postcard` encoder rejects the payload.
    #[cfg(feature = "postcard")]
    pub fn to_bytes(&self) -> RcfResult<Vec<u8>> {
        let mut out = Vec::with_capacity(VERSION_PREFIX_BYTES + 4096);
        out.extend_from_slice(&THRESHOLDED_PERSISTENCE_VERSION.to_le_bytes());
        let payload = postcard::to_allocvec(self)
            .map_err(|e| RcfError::SerializationFailed(e.to_string()))?;
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Reload a thresholded detector previously produced by
    /// [`to_bytes`](Self::to_bytes).
    ///
    /// # Errors
    ///
    /// - [`RcfError::DeserializationFailed`] when the byte slice is
    ///   too short to hold the version prefix, longer than
    ///   [`MAX_DESERIALIZE_BYTES`], or the `postcard` payload is
    ///   malformed.
    /// - [`RcfError::IncompatibleVersion`] when the embedded version
    ///   does not match [`THRESHOLDED_PERSISTENCE_VERSION`].
    ///
    /// # Security
    ///
    /// Designed for trusted checkpoints - see the module-level
    /// `# Security` section. Use [`Self::from_bytes_with_max_size`]
    /// when the deployment's expected payload exceeds
    /// [`MAX_DESERIALIZE_BYTES`].
    #[cfg(feature = "postcard")]
    pub fn from_bytes(bytes: &[u8]) -> RcfResult<Self> {
        Self::from_bytes_with_max_size(bytes, MAX_DESERIALIZE_BYTES)
    }

    /// Variant of [`Self::from_bytes`] with a caller-supplied
    /// byte-length cap.
    ///
    /// # Errors
    ///
    /// Same as [`Self::from_bytes`] with `max` replacing
    /// [`MAX_DESERIALIZE_BYTES`].
    ///
    /// # Security
    ///
    /// See module-level `# Security` notes.
    #[cfg(feature = "postcard")]
    pub fn from_bytes_with_max_size(bytes: &[u8], max: usize) -> RcfResult<Self> {
        enforce_size_cap(bytes.len(), max, "ThresholdedForest postcard")?;
        let version = read_version_prefix(bytes)?;
        if version != THRESHOLDED_PERSISTENCE_VERSION {
            return Err(RcfError::IncompatibleVersion {
                found: version,
                expected: THRESHOLDED_PERSISTENCE_VERSION,
            });
        }
        let detector: Self = postcard::from_bytes(&bytes[VERSION_PREFIX_BYTES..])
            .map_err(|e| RcfError::DeserializationFailed(e.to_string()))?;
        Ok(detector)
    }

    /// Atomically serialise the thresholded detector to `path`. Same
    /// atomic write discipline as [`RandomCutForest::to_path`].
    ///
    /// # Errors
    ///
    /// - [`RcfError::SerializationFailed`] for any filesystem or
    ///   encoder failure.
    #[cfg(all(feature = "postcard", feature = "std"))]
    pub fn to_path(&self, path: impl AsRef<std::path::Path>) -> RcfResult<()> {
        let bytes = self.to_bytes()?;
        atomic::write_atomic(path.as_ref(), &bytes)
    }

    /// Reload a thresholded detector from `path`.
    ///
    /// # Errors
    ///
    /// - [`RcfError::DeserializationFailed`] when the file cannot be
    ///   read, exceeds [`MAX_DESERIALIZE_BYTES`], or the payload is
    ///   malformed.
    /// - [`RcfError::IncompatibleVersion`] when the embedded version
    ///   does not match [`THRESHOLDED_PERSISTENCE_VERSION`].
    ///
    /// # Security
    ///
    /// Inherits the trust model of [`Self::from_bytes`].
    #[cfg(all(feature = "postcard", feature = "std"))]
    pub fn from_path(path: impl AsRef<std::path::Path>) -> RcfResult<Self> {
        let bytes = atomic::read_capped(
            path.as_ref(),
            MAX_DESERIALIZE_BYTES,
            "ThresholdedForest postcard file",
        )?;
        Self::from_bytes(&bytes)
    }

    /// Serialise the thresholded detector as JSON.
    ///
    /// # Errors
    ///
    /// Returns [`RcfError::SerializationFailed`] when `serde_json`
    /// rejects the payload.
    #[cfg(feature = "serde_json")]
    pub fn to_json(&self) -> RcfResult<String> {
        let envelope = ThresholdedJsonEnvelope {
            version: THRESHOLDED_PERSISTENCE_VERSION,
            detector: self,
        };
        serde_json::to_string(&envelope).map_err(|e| RcfError::SerializationFailed(e.to_string()))
    }

    /// Reload a thresholded detector from JSON.
    ///
    /// # Errors
    ///
    /// - [`RcfError::DeserializationFailed`] when the JSON is
    ///   malformed or longer than [`MAX_JSON_BYTES`].
    /// - [`RcfError::IncompatibleVersion`] when the embedded version
    ///   does not match [`THRESHOLDED_PERSISTENCE_VERSION`].
    ///
    /// # Security
    ///
    /// See module-level `# Security` notes.
    #[cfg(feature = "serde_json")]
    pub fn from_json(json: &str) -> RcfResult<Self> {
        Self::from_json_with_max_size(json, MAX_JSON_BYTES)
    }

    /// Variant of [`Self::from_json`] with a caller-supplied
    /// byte-length cap.
    ///
    /// # Errors
    ///
    /// Same as [`Self::from_json`] with `max` replacing
    /// [`MAX_JSON_BYTES`].
    ///
    /// # Security
    ///
    /// See module-level `# Security` notes.
    #[cfg(feature = "serde_json")]
    pub fn from_json_with_max_size(json: &str, max: usize) -> RcfResult<Self> {
        enforce_size_cap(json.len(), max, "ThresholdedForest JSON")?;
        let envelope: ThresholdedJsonEnvelopeOwned<D> = serde_json::from_str(json)
            .map_err(|e| RcfError::DeserializationFailed(e.to_string()))?;
        if envelope.version != THRESHOLDED_PERSISTENCE_VERSION {
            return Err(RcfError::IncompatibleVersion {
                found: envelope.version,
                expected: THRESHOLDED_PERSISTENCE_VERSION,
            });
        }
        Ok(envelope.detector)
    }

    /// Atomically write the thresholded detector as JSON to `path`.
    ///
    /// # Errors
    ///
    /// - [`RcfError::SerializationFailed`] for any filesystem or
    ///   encoder failure.
    #[cfg(all(feature = "serde_json", feature = "std"))]
    pub fn to_json_path(&self, path: impl AsRef<std::path::Path>) -> RcfResult<()> {
        let json = self.to_json()?;
        atomic::write_atomic(path.as_ref(), json.as_bytes())
    }

    /// Reload a thresholded detector from a JSON file at `path`.
    ///
    /// # Errors
    ///
    /// - [`RcfError::DeserializationFailed`] when the file cannot be
    ///   read, exceeds [`MAX_JSON_BYTES`], or the JSON is malformed.
    /// - [`RcfError::IncompatibleVersion`] when the embedded version
    ///   does not match [`THRESHOLDED_PERSISTENCE_VERSION`].
    ///
    /// # Security
    ///
    /// Inherits the trust model of [`Self::from_json`].
    #[cfg(all(feature = "serde_json", feature = "std"))]
    pub fn from_json_path(path: impl AsRef<std::path::Path>) -> RcfResult<Self> {
        let json = atomic::read_capped_string(
            path.as_ref(),
            MAX_JSON_BYTES,
            "ThresholdedForest JSON file",
        )?;
        Self::from_json(&json)
    }
}

/// JSON envelope used by [`RandomCutForest::to_json`] - borrows the
/// forest to avoid an unnecessary clone during serialisation.
#[cfg(feature = "serde_json")]
#[derive(serde::Serialize)]
struct JsonEnvelope<'a, const D: usize> {
    /// Persistence format version embedded alongside the payload.
    version: u32,
    /// Borrowed forest to be serialised.
    forest: &'a RandomCutForest<D>,
}

/// JSON envelope used by [`RandomCutForest::from_json`] - owns the
/// reconstructed forest.
#[cfg(feature = "serde_json")]
#[derive(serde::Deserialize)]
struct JsonEnvelopeOwned<const D: usize> {
    /// Persistence format version embedded alongside the payload.
    version: u32,
    /// Reconstructed forest owned by the envelope.
    forest: RandomCutForest<D>,
}

/// JSON envelope for [`ThresholdedForest::to_json`].
#[cfg(feature = "serde_json")]
#[derive(serde::Serialize)]
struct ThresholdedJsonEnvelope<'a, const D: usize> {
    /// Persistence format version embedded alongside the payload.
    version: u32,
    /// Borrowed detector to be serialised.
    detector: &'a ThresholdedForest<D>,
}

/// JSON envelope for [`ThresholdedForest::from_json`].
#[cfg(feature = "serde_json")]
#[derive(serde::Deserialize)]
struct ThresholdedJsonEnvelopeOwned<const D: usize> {
    /// Persistence format version embedded alongside the payload.
    version: u32,
    /// Reconstructed detector owned by the envelope.
    detector: ThresholdedForest<D>,
}

#[cfg(all(test, feature = "postcard"))]
#[allow(clippy::float_cmp, clippy::cast_precision_loss, clippy::cast_lossless)] // Roundtrip asserts bit-exact equality + small bounded counters.
mod binary_tests {
    use super::*;
    use crate::ForestBuilder;

    fn trained_forest(seed: u64, updates: usize) -> RandomCutForest<2> {
        let mut f = ForestBuilder::<2>::new()
            .num_trees(50)
            .sample_size(16)
            .seed(seed)
            .build()
            .unwrap();
        for i in 0..updates {
            #[allow(clippy::cast_precision_loss)]
            let v = i as f64 * 0.01;
            f.update([v, v + 0.5]).unwrap();
        }
        f
    }

    #[test]
    fn version_prefix_present() {
        let f = trained_forest(2026, 10);
        let bytes = f.to_bytes().unwrap();
        assert!(bytes.len() >= VERSION_PREFIX_BYTES);
        let mut v = [0_u8; 4];
        v.copy_from_slice(&bytes[..4]);
        assert_eq!(u32::from_le_bytes(v), PERSISTENCE_VERSION);
    }

    #[test]
    fn empty_forest_roundtrip() {
        let f = ForestBuilder::<4>::new()
            .num_trees(50)
            .sample_size(16)
            .seed(1)
            .build()
            .unwrap();
        let bytes = f.to_bytes().unwrap();
        let back = RandomCutForest::<4>::from_bytes(&bytes).unwrap();
        assert_eq!(back.num_trees(), f.num_trees());
        assert_eq!(back.sample_size(), f.sample_size());
        assert_eq!(back.dimension(), f.dimension());
    }

    #[test]
    fn trained_forest_score_roundtrip() {
        let f = trained_forest(7, 200);
        let bytes = f.to_bytes().unwrap();
        let back = RandomCutForest::<2>::from_bytes(&bytes).unwrap();
        let probe = [1.5_f64, 2.0];
        let s1: f64 = f.score(&probe).unwrap().into();
        let s2: f64 = back.score(&probe).unwrap().into();
        assert_eq!(s1, s2);
    }

    #[test]
    fn time_decay_roundtrip() {
        let mut f = ForestBuilder::<2>::new()
            .num_trees(50)
            .sample_size(16)
            .time_decay(0.05)
            .seed(11)
            .build()
            .unwrap();
        for i in 0..100 {
            #[allow(clippy::cast_precision_loss)]
            let v = i as f64;
            f.update([v, v]).unwrap();
        }
        let bytes = f.to_bytes().unwrap();
        let back = RandomCutForest::<2>::from_bytes(&bytes).unwrap();
        assert_eq!(f.config().time_decay, back.config().time_decay);
        let probe = [10.0_f64, 10.0];
        assert_eq!(
            f64::from(f.score(&probe).unwrap()),
            f64::from(back.score(&probe).unwrap())
        );
    }

    #[test]
    fn truncated_bytes_rejected() {
        let bytes = [0_u8; 2];
        let err = RandomCutForest::<2>::from_bytes(&bytes).unwrap_err();
        assert!(matches!(err, RcfError::DeserializationFailed(_)));
    }

    #[test]
    fn version_mismatch_rejected() {
        let f = trained_forest(2026, 5);
        let mut bytes = f.to_bytes().unwrap();
        let bogus_version = (PERSISTENCE_VERSION + 99).to_le_bytes();
        bytes[..VERSION_PREFIX_BYTES].copy_from_slice(&bogus_version);
        let err = RandomCutForest::<2>::from_bytes(&bytes).unwrap_err();
        match err {
            RcfError::IncompatibleVersion { found, expected } => {
                assert_eq!(found, PERSISTENCE_VERSION + 99);
                assert_eq!(expected, PERSISTENCE_VERSION);
            }
            other => panic!("expected IncompatibleVersion, got {other:?}"),
        }
    }

    #[test]
    fn malformed_payload_rejected() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&PERSISTENCE_VERSION.to_le_bytes());
        bytes.extend_from_slice(&[0xFF; 16]);
        let err = RandomCutForest::<2>::from_bytes(&bytes).unwrap_err();
        assert!(matches!(err, RcfError::DeserializationFailed(_)));
    }

    #[test]
    fn oversize_payload_rejected_by_default_cap() {
        // Synthesise a payload larger than MAX_DESERIALIZE_BYTES
        // by extending the version prefix with a tail of garbage.
        // Real-world snapshots do not approach the cap; the test
        // proves the cap fires before postcard sees the bytes.
        let mut bytes = Vec::with_capacity(MAX_DESERIALIZE_BYTES + 16);
        bytes.extend_from_slice(&PERSISTENCE_VERSION.to_le_bytes());
        bytes.resize(MAX_DESERIALIZE_BYTES + 1, 0xAA);
        let err = RandomCutForest::<2>::from_bytes(&bytes).unwrap_err();
        assert!(matches!(err, RcfError::DeserializationFailed(_)));
    }

    #[test]
    fn from_bytes_with_max_size_accepts_higher_cap() {
        // A legitimate snapshot must round-trip through the
        // explicit-cap variant exactly like the default path.
        let f = trained_forest(7, 50);
        let bytes = f.to_bytes().unwrap();
        let back =
            RandomCutForest::<2>::from_bytes_with_max_size(&bytes, MAX_DESERIALIZE_BYTES).unwrap();
        assert_eq!(back.updates_seen(), f.updates_seen());
    }

    #[test]
    fn from_bytes_with_max_size_rejects_below_payload_size() {
        // Setting the cap below the payload size must reject.
        let f = trained_forest(7, 50);
        let bytes = f.to_bytes().unwrap();
        let too_tight = bytes.len() - 1;
        let err = RandomCutForest::<2>::from_bytes_with_max_size(&bytes, too_tight).unwrap_err();
        assert!(matches!(err, RcfError::DeserializationFailed(_)));
    }

    #[test]
    fn updates_seen_counter_roundtrips() {
        let f = trained_forest(42, 75);
        let before = f.updates_seen();
        let bytes = f.to_bytes().unwrap();
        let back = RandomCutForest::<2>::from_bytes(&bytes).unwrap();
        assert_eq!(back.updates_seen(), before);
    }
}

#[cfg(all(test, feature = "serde_json"))]
#[allow(clippy::float_cmp, clippy::cast_precision_loss, clippy::cast_lossless)]
mod json_tests {
    use super::*;
    use crate::ForestBuilder;

    fn small_trained() -> RandomCutForest<2> {
        let mut f = ForestBuilder::<2>::new()
            .num_trees(50)
            .sample_size(8)
            .seed(2026)
            .build()
            .unwrap();
        for i in 0..30 {
            #[allow(clippy::cast_precision_loss)]
            let v = i as f64;
            f.update([v, v + 1.0]).unwrap();
        }
        f
    }

    #[test]
    fn json_roundtrip_preserves_score() {
        let f = small_trained();
        let json = f.to_json().unwrap();
        let back = RandomCutForest::<2>::from_json(&json).unwrap();
        let probe = [3.0_f64, 4.0];
        let s1: f64 = f.score(&probe).unwrap().into();
        let s2: f64 = back.score(&probe).unwrap().into();
        assert_eq!(s1, s2);
    }

    #[test]
    fn json_envelope_carries_version_field() {
        let f = small_trained();
        let json = f.to_json().unwrap();
        assert!(json.contains("\"version\""));
        assert!(json.contains(&format!(":{PERSISTENCE_VERSION}")));
    }

    #[test]
    fn json_version_mismatch_rejected() {
        let f = small_trained();
        let json = f.to_json().unwrap();
        let bogus = json.replace(
            &format!("\"version\":{PERSISTENCE_VERSION}"),
            &format!("\"version\":{}", PERSISTENCE_VERSION + 99),
        );
        let err = RandomCutForest::<2>::from_json(&bogus).unwrap_err();
        assert!(matches!(err, RcfError::IncompatibleVersion { .. }));
    }

    #[test]
    fn json_malformed_rejected() {
        assert!(matches!(
            RandomCutForest::<2>::from_json("not json").unwrap_err(),
            RcfError::DeserializationFailed(_)
        ));
    }

    #[test]
    fn json_oversize_payload_rejected_by_default_cap() {
        // Synthesise a JSON string larger than MAX_JSON_BYTES via
        // explicit-cap variant - feeding a real 1 GiB string into
        // the default-cap variant would cost the test runner too
        // much memory.
        let f = small_trained();
        let json = f.to_json().unwrap();
        let err = RandomCutForest::<2>::from_json_with_max_size(&json, json.len() - 1).unwrap_err();
        assert!(matches!(err, RcfError::DeserializationFailed(_)));
    }

    #[test]
    fn json_with_max_size_round_trips_at_default_cap() {
        let f = small_trained();
        let json = f.to_json().unwrap();
        let back = RandomCutForest::<2>::from_json_with_max_size(&json, MAX_JSON_BYTES).unwrap();
        let probe = [3.0_f64, 4.0];
        let s1: f64 = f.score(&probe).unwrap().into();
        let s2: f64 = back.score(&probe).unwrap().into();
        assert_eq!(s1, s2);
    }
}
