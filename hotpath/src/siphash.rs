//! `SipHash-1-3` over one `u64`, the keyed hash behind every hash-based admission.

/// One `SipRound` over the four-word state.
#[inline]
pub(crate) fn sip_round(v: &mut [u64; 4]) {
    v[0] = v[0].wrapping_add(v[1]);
    v[1] = v[1].rotate_left(13) ^ v[0];
    v[0] = v[0].rotate_left(32);
    v[2] = v[2].wrapping_add(v[3]);
    v[3] = v[3].rotate_left(16) ^ v[2];
    v[0] = v[0].wrapping_add(v[3]);
    v[3] = v[3].rotate_left(21) ^ v[0];
    v[2] = v[2].wrapping_add(v[1]);
    v[1] = v[1].rotate_left(17) ^ v[2];
    v[2] = v[2].rotate_left(32);
}

/// `SipHash-C-D` of the eight little-endian bytes of `m` under the
/// 128-bit key `(k0, k1)`: one message block, then the length block.
#[inline]
pub(crate) fn siphash_u64<const C: usize, const D: usize>(k0: u64, k1: u64, m: u64) -> u64 {
    let mut v = [
        k0 ^ 0x736f_6d65_7073_6575,
        k1 ^ 0x646f_7261_6e64_6f6d,
        k0 ^ 0x6c79_6765_6e65_7261,
        k1 ^ 0x7465_6462_7974_6573,
    ];
    for block in [m, 8_u64 << 56] {
        v[3] ^= block;
        for _ in 0..C {
            sip_round(&mut v);
        }
        v[0] ^= block;
    }
    v[2] ^= 0xff;
    for _ in 0..D {
        sip_round(&mut v);
    }
    v[0] ^ v[1] ^ v[2] ^ v[3]
}

/// `SipHash-1-3` - the keyed PRF behind every hash-based admission
/// decision in this crate, and the variant `std` uses for `HashMap`.
/// A PRF rather than a keyed bijection: observing which inputs were
/// admitted reveals nothing that predicts the next decision.
#[inline]
pub(crate) fn siphash13_u64(k0: u64, k1: u64, m: u64) -> u64 {
    siphash_u64::<1, 3>(k0, k1, m)
}
