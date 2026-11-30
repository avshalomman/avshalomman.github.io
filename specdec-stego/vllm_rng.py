"""Exact Python/NumPy replica of vLLM v1 speculative decoding RNG primitives.

Mirrors:
  - vllm/v1/worker/gpu/sample/gumbel.py:
      murmur3_hash32, murmur3_uniform32, _log1p_neg_stable,
      spec_step_seed, _DRAFT_NOISE_SALT, gumbel_noised_argmax
  - vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:
      tl_rand32 (Triton Philox4x32-10 + uint_to_uniform_float, clamped at _TL_RAND_MIN)
"""

from __future__ import annotations

import numpy as np

# Exact constants from vllm/v1/worker/gpu/sample/gumbel.py
TL_RAND_MIN = np.float32(4.6566127342e-10)
DRAFT_NOISE_SALT = 1 << 30
MASK32 = np.uint32(0xFFFFFFFF)


def spec_step_seed(seed: int, step: int) -> int:
    """vllm/v1/worker/gpu/sample/gumbel.py: spec_step_seed(seed, step)."""
    # Preserve signed int64 wrap-around semantics matching Triton tl.int64
    val = (int(seed) & 0xFFFFFFFFFFFFFFFF) ^ ((int(step) & 0xFFFFFFFF) << 32)
    if val >= (1 << 63):
        val -= 1 << 64
    return val


def _rotl32(value: np.ndarray, shift: int) -> np.ndarray:
    v = value.astype(np.uint32, copy=False)
    return ((v << np.uint32(shift)) | (v >> np.uint32(32 - shift))).astype(np.uint32)


def _murmur3_mix(h: np.ndarray, key: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        k = (key.astype(np.uint32) * np.uint32(0xCC9E2D51)).astype(np.uint32)
        k = _rotl32(k, 15)
        k = (k * np.uint32(0x1B873593)).astype(np.uint32)
        h = (h.astype(np.uint32) ^ k).astype(np.uint32)
        h = _rotl32(h, 13)
        h = (h * np.uint32(5) + np.uint32(0xE6546B64)).astype(np.uint32)
    return h


def _murmur3_fmix32(h: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        h = (h ^ (h >> np.uint32(16))).astype(np.uint32)
        h = (h * np.uint32(0x85EBCA6B)).astype(np.uint32)
        h = (h ^ (h >> np.uint32(13))).astype(np.uint32)
        h = (h * np.uint32(0xC2B2AE35)).astype(np.uint32)
        h = (h ^ (h >> np.uint32(16))).astype(np.uint32)
    return h


def murmur3_hash32(
    seed: int | np.ndarray,
    pos: int | np.ndarray,
    offset: int | np.ndarray,
    domain: int = 0,
) -> np.ndarray:
    """Vectorized bit-exact replica of gumbel.py:murmur3_hash32."""
    seed_u64 = np.asarray(seed, dtype=np.int64).view(np.uint64)
    pos_u64 = np.asarray(pos, dtype=np.int64).view(np.uint64)
    off_u32 = (np.asarray(offset, dtype=np.int64).view(np.uint64) & np.uint64(0xFFFFFFFF)).astype(
        np.uint32
    )

    seed_lo = (seed_u64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    seed_hi = ((seed_u64 >> np.uint64(32)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    pos_lo = (pos_u64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)

    h = np.broadcast_to(np.uint32(domain), np.broadcast(seed_lo, pos_lo, off_u32).shape).copy()
    h = _murmur3_mix(h, np.broadcast_to(seed_lo, h.shape))
    h = _murmur3_mix(h, np.broadcast_to(seed_hi, h.shape))
    h = _murmur3_mix(h, np.broadcast_to(pos_lo, h.shape))
    h = _murmur3_mix(h, np.broadcast_to(off_u32, h.shape))
    return _murmur3_fmix32((h ^ np.uint32(16)).astype(np.uint32))


def murmur3_uniform32(
    seed: int | np.ndarray,
    pos: int | np.ndarray,
    offset: int | np.ndarray,
) -> np.ndarray:
    """Bit-exact replica of gumbel.py:murmur3_uniform32."""
    random32 = murmur3_hash32(seed, pos, offset)
    hi16 = (random32 >> np.uint32(16)).astype(np.int32)
    lo16 = (random32 & np.uint32(0xFFFF)).astype(np.int32)
    return (
        hi16.astype(np.float32) * np.float32(1.52587890625e-05)
        + (lo16.astype(np.float32) + np.float32(0.5)) * np.float32(2.3283064365386963e-10)
    ).astype(np.float32)


def _log1p_neg_stable(value: np.ndarray) -> np.ndarray:
    """Bit-exact replica of gumbel.py:_log1p_neg_stable."""
    v = value.astype(np.float32, copy=False)
    p = np.full_like(v, np.float32(1.0 / 8.0))
    for denom in (7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0):
        p = np.float32(1.0 / denom) + v * p
    series = -v * p
    direct = np.log(np.maximum(np.float32(1.0) - v, np.float32(5.960464477539063e-08)))
    return np.where(v < np.float32(0.25), series, direct).astype(np.float32)


def gumbel_noise_fp32(
    seed: int,
    pos: int,
    vocab_size: int,
    *,
    is_drafting: bool = False,
    spec_step: int | None = None,
) -> np.ndarray:
    """Return [vocab_size] fp32 Gumbel noise matching gumbel.py:gumbel_block_argmax."""
    eff_seed = spec_step_seed(seed, spec_step) if spec_step is not None else int(seed)
    eff_pos = int(pos) + (DRAFT_NOISE_SALT if is_drafting else 0)
    keys = np.arange(vocab_size, dtype=np.int64)
    u = murmur3_uniform32(eff_seed, eff_pos, keys)
    return (-np.log(-_log1p_neg_stable(u))).astype(np.float32)


# --- Triton Philox4x32-10 replica for tl_rand32(seed, pos, includes_zero=False) ---

_PHILOX_M0 = 0xD2511F53
_PHILOX_M1 = 0xCD9E8D57
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85


def _philox4x32_10(seed: int, offset: int) -> int:
    """Exact scalar Philox4x32-10 returning the first uint32 lane (Triton tl.randint)."""
    seed_u64 = int(seed) & 0xFFFFFFFFFFFFFFFF
    k0 = seed_u64 & 0xFFFFFFFF
    k1 = (seed_u64 >> 32) & 0xFFFFFFFF
    c0 = int(offset) & 0xFFFFFFFF
    c1 = 0
    c2 = 0
    c3 = 0
    for _ in range(10):
        p0 = c0 * _PHILOX_M0
        lo0 = p0 & 0xFFFFFFFF
        hi0 = (p0 >> 32) & 0xFFFFFFFF
        p1 = c2 * _PHILOX_M1
        lo1 = p1 & 0xFFFFFFFF
        hi1 = (p1 >> 32) & 0xFFFFFFFF
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = (k0 + _PHILOX_W0) & 0xFFFFFFFF
        k1 = (k1 + _PHILOX_W1) & 0xFFFFFFFF
    return c0


def tl_rand32(seed: int, pos: int, *, includes_zero: bool = False) -> np.float32:
    """Replica of Triton's tl.rand(seed, pos) + vLLM's tl_rand32 clamp.

    Triton's uint_to_uniform_float maps uint32 -> signed int32, flips negatives
    (x = where(x < 0, -x - 1, x)), and multiplies by 4.6566127342e-10 (2**-31).
    """
    r = _philox4x32_10(seed, pos)
    # Signed int32 view in [-2^31, 2^31 - 1]
    s = r - (1 << 32) if r >= (1 << 31) else r
    # Map to [0, 2^31 - 1] matching Triton's uint_to_uniform_float
    nonneg = -s - 1 if s < 0 else s
    u = np.float32(nonneg) * np.float32(4.6566127342e-10)
    if not includes_zero:
        u = np.maximum(u, TL_RAND_MIN)
    return np.float32(u)


def verify_vllm_known_answers() -> None:
    """Assert bit-exact agreement with vLLM tests/v1/worker/test_gpu_gumbel_sample.py."""
    seeds = np.array(
        [0, 1, -1, 0x123456789ABCDEF, -(1 << 63), (1 << 63) - 1],
        dtype=np.int64,
    )
    positions = np.array(
        [0, 2, 17, 123456789, 1 << 30, (1 << 30) + 7],
        dtype=np.int64,
    )
    offsets = np.array(
        [0, 3, 1023, 199999, 4096, 0xFFFFFFFF],
        dtype=np.int64,
    )
    hashes = murmur3_hash32(seeds, positions, offsets).tolist()
    domain_hashes = murmur3_hash32(
        seeds, positions, offsets, domain=0x9E3779B9
    ).tolist()

    expected_hashes = [
        0x8134CDF8,
        0x23B53F91,
        0xC8C13C14,
        0x5DDE974F,
        0xF1A9355B,
        0xD952F9AA,
    ]
    expected_domain_hashes = [
        0xD28AD962,
        0xE3AAF818,
        0xD223C51C,
        0x0547D2FE,
        0x3AED160F,
    ]
    assert hashes == expected_hashes, f"Mismatch: {hashes} != {expected_hashes}"
    assert domain_hashes[:5] == expected_domain_hashes, (
        f"Domain mismatch: {domain_hashes[:5]} != {expected_domain_hashes}"
    )


if __name__ == "__main__":
    verify_vllm_known_answers()
    print("All vLLM murmur3_hash32 known-answer tests PASSED (bit-exact)!")
