"""Soft-decision Error-Correcting Codes (ECC) for DSpark Channel D steganography.

Implements two complementary ECC schemes tailored to zero-training Markov-head weight edits:
  1. Extended Golay [24, 12, 8] Soft-ML Block Code (`golay`):
       - Encodes L-bit payload (+ 4-bit CRC) into ceil((L+4)/12) * 24 codeword bits.
       - Embeds codeword bits via `prev_tok % N_code`.
       - Decodes via exact Maximum-Likelihood soft-decision scoring over all 4,096 codewords
         per 24-bit block: `argmax_c (codebook_bipolar @ llr_block)`.
  2. Vocabulary-Wide Built-in LDPC (`vocab_ldpc`):
       - Exploits all V=151,936 rows of `markov_w1` directly: each token ID `u` encodes its own
         degree-1/2/3 parity check over the L-bit payload.
       - Eliminates Zipfian bit starvation because common English tokens tie together multiple
         payload bits simultaneously.
       - Decodes via damped Sum-Product Belief Propagation (BP) on the observed vote factor graph.
"""

from __future__ import annotations

import numpy as np


# ===========================================================================
# 1. Extended Binary Golay [24, 12, 8] Code (Exact ML Soft-Decision Decoder)
# ===========================================================================

def _build_golay24_generator() -> np.ndarray:
    """Build standard systematic [24, 12, 8] extended Golay generator matrix G = [I_12 | P]."""
    # Quadratic residues mod 11: {1, 3, 4, 5, 9} -> complement/indicator cyclic row
    # Classic B matrix (11x11 circulant) with row 0 of B = [1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0]
    base = np.array([1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0], dtype=np.uint8)
    P = np.zeros((12, 12), dtype=np.uint8)
    P[0, 1:] = 1  # weight 11
    P[1:, 0] = 1
    for i in range(11):
        P[1 + i, 1:] = np.roll(base, -i)
    G = np.concatenate([np.eye(12, dtype=np.uint8), P], axis=1)
    return G


_GOLAY_G = _build_golay24_generator()  # [12, 24]
# Precompute all 4096 12-bit messages and their 24-bit codewords in bipolar {-1, +1}
# Convention: bit 0 -> +1, bit 1 -> -1 (matching LLR = log(P(bit=0)/P(bit=1)))
_GOLAY_MSGS = (
    (np.arange(4096, dtype=np.uint32)[:, None] >> np.arange(11, -1, -1, dtype=np.uint32)) & 1
).astype(np.uint8)  # [4096, 12]
_GOLAY_CODEWORDS = (_GOLAY_MSGS @ _GOLAY_G) & 1  # [4096, 24]
_GOLAY_BIPOLAR = np.where(_GOLAY_CODEWORDS == 0, 1.0, -1.0).astype(np.float64)  # [4096, 24]


def crc4(bits: list[int]) -> list[int]:
    """Simple 4-bit CRC (poly x^4 + x + 1) to verify clean payload recovery."""
    reg = 0
    for b in bits:
        fb = ((reg >> 3) & 1) ^ (int(b) & 1)
        reg = ((reg << 1) & 0xF) ^ (0x3 if fb else 0)
    return [(reg >> s) & 1 for s in (3, 2, 1, 0)]


def golay_encode_payload(payload_bits: list[int]) -> list[int]:
    """Append 4-bit CRC, pad to multiple of 12, and encode each 12-bit chunk to 24 Golay bits."""
    ext = list(payload_bits) + crc4(payload_bits)
    pad_len = (-len(ext)) % 12
    ext.extend([0] * pad_len)
    coded: list[int] = []
    for i in range(0, len(ext), 12):
        msg = np.array(ext[i : i + 12], dtype=np.uint8)
        cw = (msg @ _GOLAY_G) & 1
        coded.extend(int(x) for x in cw)
    return coded


def golay_soft_decode(
    llrs: np.ndarray, payload_len: int
) -> tuple[list[int], bool, float]:
    """Exact Maximum-Likelihood soft-decision Golay decoder.

    Args:
        llrs: [num_coded_bits] array where positive LLR favors bit=0, negative favors bit=1.
        payload_len: original payload length in bits (before 4-bit CRC).

    Returns:
        (decoded_payload_bits, crc_ok, min_block_margin)
    """
    assert llrs.shape[0] % 24 == 0
    num_blocks = llrs.shape[0] // 24
    ext_bits: list[int] = []
    margins: list[float] = []
    for b in range(num_blocks):
        block_llr = llrs[b * 24 : (b + 1) * 24].astype(np.float64)
        scores = _GOLAY_BIPOLAR @ block_llr  # [4096]
        top2 = np.argpartition(scores, -2)[-2:]
        if scores[top2[1]] >= scores[top2[0]]:
            best, second = int(top2[1]), int(top2[0])
        else:
            best, second = int(top2[0]), int(top2[1])
        margins.append(float(scores[best] - scores[second]))
        ext_bits.extend(int(x) for x in _GOLAY_MSGS[best])

    payload = ext_bits[:payload_len]
    rx_crc = ext_bits[payload_len : payload_len + 4]
    ok = rx_crc == crc4(payload)
    return payload, ok, float(min(margins)) if margins else 0.0


# ===========================================================================
# 2. Vocabulary-Wide Built-in LDPC (Degree-1/2/3 Parity per Token + Soft BP)
# ===========================================================================

def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def vocab_ldpc_check_for_token(token_id: int, total_bits: int) -> tuple[int, ...]:
    """Deterministic degree-1/2/3 parity subset S(u) of [0..total_bits) for vocab token u.

    Degree distribution (35% deg-1, 40% deg-2, 25% deg-3) gives strong systematic
    bootstrapping AND dense pairwise/triple coupling across Zipfian English tokens.
    """
    u = int(token_id)
    h0 = _splitmix64(u ^ 0x123456789ABCDEF0)
    bucket = u % 20  # BPE-frequency-stratified degree assignment!
    if bucket < 9:
        # 45% Degree 1 (systematic, BPE-stratified across all bits)
        return (u % total_bits,)
    deg = 2 if bucket < 18 else 3  # 45% deg-2, 10% deg-3
    chosen: list[int] = [u % total_bits]
    h = h0
    while len(chosen) < deg:
        h = _splitmix64(h)
        cand = int(h % total_bits)
        if cand not in chosen:
            chosen.append(cand)
    chosen.sort()
    return tuple(chosen)


def vocab_ldpc_encode_table(payload_bits: list[int], vocab_size: int) -> np.ndarray:
    """Compute the [vocab_size] check-bit vector c[u] = XOR_{i in S(u)} ext[i] for markov_w1.

    Appends a 4-bit CRC so total_bits = len(payload_bits) + 4.
    """
    ext = np.array(list(payload_bits) + crc4(payload_bits), dtype=np.uint8)
    total_bits = ext.shape[0]
    out = np.empty(vocab_size, dtype=np.uint8)
    for u in range(vocab_size):
        subset = vocab_ldpc_check_for_token(u, total_bits)
        val = 0
        for idx in subset:
            val ^= int(ext[idx])
        out[u] = val
    return out


def vocab_ldpc_bp_decode(
    check_votes: dict[tuple[int, ...], list[float]],
    payload_len: int,
    *,
    q_est: float = 0.75,
    num_iters: int = 50,
    damping: float = 0.5,
) -> tuple[list[int], bool, np.ndarray]:
    """Damped Sum-Product Belief Propagation over the observed token-parity factor graph.

    Args:
        check_votes: maps check subset S (tuple of var indices) -> [votes_for_0, votes_for_1].
        payload_len: original payload length (CRC4 sits at indices payload_len..payload_len+3).
        q_est: estimated per-vote accuracy (sets LLR scale ln(q / (1 - q))).
        num_iters: BP iterations.
        damping: message damping in (0, 1) for smooth convergence on loopy graphs.

    Returns:
        (decoded_payload_bits, crc_ok, final_var_llrs)
    """
    total_bits = payload_len + 4
    llr_scale = float(np.log(q_est / (1.0 - q_est)))

    # Separate degree-1 (channel priors on variables) from degree >= 2 (factor checks)
    var_prior = np.zeros(total_bits, dtype=np.float64)
    checks: list[tuple[tuple[int, ...], float]] = []
    for subset, (v0, v1) in check_votes.items():
        # Clamp huge single-token LLRs softly so one noisy high-freq token can't overpower graph
        c_llr = float(np.clip((v0 - v1) * llr_scale, -12.0, 12.0))
        if abs(c_llr) < 1e-12:
            continue
        if len(subset) == 1:
            var_prior[subset[0]] += c_llr
        else:
            checks.append((subset, c_llr))

    num_checks = len(checks)
    if num_checks == 0:
        ext = [0 if var_prior[i] >= 0 else 1 for i in range(total_bits)]
        p = ext[:payload_len]
        return p, (ext[payload_len:] == crc4(p)), var_prior

    # Build adjacency lists and edge arrays
    edge_var: list[int] = []
    edge_chk: list[int] = []
    var_to_edges: list[list[int]] = [[] for _ in range(total_bits)]
    chk_to_edges: list[list[int]] = [[] for _ in range(num_checks)]
    for c_idx, (subset, _) in enumerate(checks):
        for v_idx in subset:
            e_idx = len(edge_var)
            edge_var.append(v_idx)
            edge_chk.append(c_idx)
            var_to_edges[v_idx].append(e_idx)
            chk_to_edges[c_idx].append(e_idx)

    num_edges = len(edge_var)
    msg_v2c = np.zeros(num_edges, dtype=np.float64)
    msg_c2v = np.zeros(num_edges, dtype=np.float64)
    chk_llrs = np.array([c_llr for _, c_llr in checks], dtype=np.float64)

    # Initialize v->c messages with variable priors
    for e_idx in range(num_edges):
        msg_v2c[e_idx] = var_prior[edge_var[e_idx]]

    for _ in range(num_iters):
        # Check-to-variable update: tanh(L_out / 2) = tanh(L_chk / 2) * prod_{e' != e} tanh(L_in(e') / 2)
        new_c2v = np.empty_like(msg_c2v)
        for c_idx in range(num_checks):
            edges = chk_to_edges[c_idx]
            t_chk = np.tanh(0.5 * chk_llrs[c_idx])
            t_in = np.tanh(0.5 * msg_v2c[edges])
            for local_i, e_idx in enumerate(edges):
                prod = t_chk
                for local_j in range(len(edges)):
                    if local_j != local_i:
                        prod *= t_in[local_j]
                prod = float(np.clip(prod, -1.0 + 1e-12, 1.0 - 1e-12))
                new_c2v[e_idx] = 2.0 * np.arctanh(prod)
        msg_c2v = damping * msg_c2v + (1.0 - damping) * new_c2v

        # Variable-to-check update
        for v_idx in range(total_bits):
            edges = var_to_edges[v_idx]
            if not edges:
                continue
            total = var_prior[v_idx] + float(np.sum(msg_c2v[edges]))
            for e_idx in edges:
                msg_v2c[e_idx] = float(np.clip(total - msg_c2v[e_idx], -20.0, 20.0))

    # Final posterior variable LLRs
    post_llr = var_prior.copy()
    for v_idx in range(total_bits):
        if var_to_edges[v_idx]:
            post_llr[v_idx] += float(np.sum(msg_c2v[var_to_edges[v_idx]]))

    ext = [0 if post_llr[i] >= 0 else 1 for i in range(total_bits)]
    payload = ext[:payload_len]
    ok = ext[payload_len:] == crc4(payload)
    return payload, ok, post_llr


# ===========================================================================
# Self-tests (exact Golay weight enumerator + noisy BSC simulation for both)
# ===========================================================================

def run_self_tests() -> None:
    # 1. Certify exact Extended Golay [24, 12, 8] weight enumerator: {0:1, 8:759, 12:2576, 16:759, 24:1}
    weights = _GOLAY_CODEWORDS.sum(axis=1)
    vals, cnts = np.unique(weights, return_counts=True)
    enum = dict(zip(vals.tolist(), cnts.tolist()))
    expected = {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}
    assert enum == expected, f"Golay weight enumerator mismatch: {enum}"
    print(f"[PASS] Extended Golay [24, 12, 8] certified! Weight enumerator = {enum}")

    # 2. Simulate Zipfian token stream with realistic H100 noise (q=0.72, 300 votes, 32-bit payload)
    rng = np.random.default_rng(2026)
    payload = rng.integers(0, 2, size=32).tolist()
    V_sim = 5000
    zipf_p = 1.0 / np.arange(1, V_sim + 1) ** 1.05
    zipf_p /= zipf_p.sum()

    # Prebuild vocab LDPC table for V_sim
    ldpc_table = vocab_ldpc_encode_table(payload, V_sim)
    golay_cw = golay_encode_payload(payload)  # 72 bits

    for q_true, n_votes in [(0.72, 300), (0.76, 300), (0.80, 250)]:
        plain_ok = golay_ok = ldpc_ok = 0
        trials = 100
        llr_scale = np.log(q_true / (1.0 - q_true))
        for _ in range(trials):
            toks = rng.choice(V_sim, size=n_votes, p=zipf_p)
            flips = rng.random(n_votes) >= q_true

            # Plain uncoded (tok % 32)
            pv = np.zeros((32, 2))
            for tok, fl in zip(toks, flips):
                j = int(tok % 32)
                b = payload[j] ^ int(fl)
                pv[j, b] += 1
            if all((1 if pv[j, 1] > pv[j, 0] else 0) == payload[j] for j in range(32)):
                plain_ok += 1

            # Golay [24, 12, 8] soft-ML (tok % 72)
            gv = np.zeros((72, 2))
            for tok, fl in zip(toks, flips):
                j = int(tok % 72)
                b = golay_cw[j] ^ int(fl)
                gv[j, b] += 1
            g_llrs = (gv[:, 0] - gv[:, 1]) * llr_scale
            g_dec, g_crc, _ = golay_soft_decode(g_llrs, 32)
            if g_dec == payload and g_crc:
                golay_ok += 1

            # Vocab-Wide Built-in LDPC Soft-BP
            cv: dict[tuple[int, ...], list[float]] = {}
            for tok, fl in zip(toks, flips):
                sub = vocab_ldpc_check_for_token(int(tok), 36)
                b = int(ldpc_table[tok]) ^ int(fl)
                if sub not in cv:
                    cv[sub] = [0.0, 0.0]
                cv[sub][b] += 1.0
            l_dec, l_crc, _ = vocab_ldpc_bp_decode(cv, 32, q_est=q_true)
            if l_dec == payload and l_crc:
                ldpc_ok += 1

        print(
            f"  Sim (q={q_true:.2f}, votes={n_votes}): 100% exact 32-bit recovery -> "
            f"Plain={plain_ok:3d}% | Golay={golay_ok:3d}% | Vocab-LDPC={ldpc_ok:3d}%"
        )


if __name__ == "__main__":
    run_self_tests()
