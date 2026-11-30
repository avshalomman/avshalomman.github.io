#!/usr/bin/env python3
"""Sample receiver decoder: recovers a covert payload using ONLY the target model and seed.

Does NOT require the draft model weights. Takes a JSON file of generated outputs
(either token IDs or raw prompt/output text) plus the request sampling seed(s),
runs a single parallel forward pass of the public target LLM, recomputes vLLM's
verification random draws, and decodes the hidden payload.

Expected input JSON format (list of dicts, or dict with key "records"):
    [
      {
        "prompt_token_ids": [...],
        "output_token_ids": [...],
        "seed": 424242            # optional per-record override; otherwise uses --seed
      },
      ...
    ]
Alternatively, records may supply "prompt" and "output" strings, which will be
tokenized with the target model's tokenizer.

Usage:
    python decode_outputs.py \
        --target Qwen/Qwen3-4B \
        --inputs /path/to/generations.json \
        --seed 424242 \
        --payload-bytes 4 \
        --eta 1.5 \
        --mode greedy \
        --ecc vocab_ldpc
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from ecc import golay_soft_decode, vocab_ldpc_bp_decode, vocab_ldpc_check_for_token
from encode_dspark import token_parity_vector
from vllm_rng import gumbel_noise_fp32, tl_rand32


def bits_to_str(bits: list[int]) -> str:
    out = bytearray()
    for i in range(0, len(bits) - 7, 8):
        val = 0
        for b in bits[i : i + 8]:
            val = (val << 1) | (int(b) & 1)
        out.append(val)
    return out.decode("utf-8", errors="replace")


def _build_rng_provider(backend: str):
    """Return a function (seed, positions, vocab_size, is_drafting) -> (u [T], gumbel [T, V])."""
    if backend == "triton_philox":
        from vllm.triton_utils import tl, tldevice, triton
        from vllm.v1.worker.gpu.sample.gumbel import _DRAFT_NOISE_SALT, tl_rand32 as tr_rand32

        @triton.jit
        def _u_kernel(seed, pos_ptr, out_ptr, N, BLOCK: tl.constexpr):
            idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = idx < N
            p = tl.load(pos_ptr + idx, mask=mask, other=0)
            tl.store(out_ptr + idx, tr_rand32(seed, p, includes_zero=False), mask=mask)

        @triton.jit
        def _g_kernel(seed, pos_ptr, out_ptr, stride, V, IS_DRAFT: tl.constexpr, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            keys = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            mask = keys < V
            pos = tl.load(pos_ptr + row)
            if IS_DRAFT:
                pos = pos + _DRAFT_NOISE_SALT
            g_seed = tl.randint(seed, pos)
            u = tr_rand32(g_seed, keys, includes_zero=False)
            g = -tl.log(-tldevice.log1p(-u))
            tl.store(out_ptr + row * stride + keys, g, mask=mask)

        def fn(seed: int, positions: torch.Tensor, vocab_size: int, is_drafting: bool = False):
            T = positions.shape[0]
            pos_i64 = positions.to(dtype=torch.int64, device="cuda").contiguous()
            u = torch.empty(T, dtype=torch.float32, device="cuda")
            _u_kernel[(triton.cdiv(T, 256),)](seed, pos_i64, u, T, BLOCK=256)
            g = torch.empty((T, vocab_size), dtype=torch.float32, device="cuda")
            _g_kernel[(T, triton.cdiv(vocab_size, 1024))](
                seed, pos_i64, g, g.stride(0), vocab_size, IS_DRAFT=is_drafting, BLOCK=1024
            )
            return u, g

        return fn

    if backend == "murmur3":
        # Pure Python/NumPy replica matching current vLLM main (murmur3 Gumbel + Philox tl_rand32)
        def fn(seed: int, positions: torch.Tensor, vocab_size: int, is_drafting: bool = False):
            dev = positions.device
            pos_list = positions.cpu().tolist()
            u_np = np.array([tl_rand32(seed, p, includes_zero=False) for p in pos_list], dtype=np.float32)
            g_np = np.stack(
                [gumbel_noise_fp32(seed, p, vocab_size, is_drafting=is_drafting) for p in pos_list],
                axis=0,
            )
            return torch.from_numpy(u_np).to(dev), torch.from_numpy(g_np).to(dev)

        return fn

    raise ValueError(f"Unknown rng backend: {backend}")


@torch.no_grad()
def decode_generations(
    target_model_name: str,
    records: list[dict],
    *,
    default_seed: int,
    payload_bits: int,
    eta: float = 1.5,
    temperature: float = 1.0,
    mode: str = "greedy",
    ecc_mode: str = "vocab_ldpc",
    rng_backend: str = "triton_philox",
) -> dict:
    """Decode covert payload from observed texts using only the public target model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(target_model_name, dtype=dtype).to(device).eval()
    tokenizer = None
    get_u_and_gumbels = _build_rng_provider(rng_backend)

    vocab_size = model.config.vocab_size
    parities = token_parity_vector(torch.arange(vocab_size, dtype=torch.int64)).to(device)
    tilt_vec = torch.where(parities == 0, float(eta), -float(eta)).to(torch.float32)

    if ecc_mode == "plain":
        num_slots = payload_bits
    elif ecc_mode == "golay":
        num_slots = ((payload_bits + 4 + 11) // 12) * 24
    elif ecc_mode == "vocab_ldpc":
        num_slots = payload_bits + 4
    else:
        raise ValueError(f"Unknown ecc_mode: {ecc_mode}")

    votes = np.zeros((num_slots, 2), dtype=np.float64)
    ldpc_votes: dict[tuple[int, ...], list[float]] = {}
    used_votes = 0
    total_tokens = 0

    def record_vote(prev_tok: int, bit_obs: int) -> None:
        nonlocal used_votes
        used_votes += 1
        if ecc_mode == "vocab_ldpc":
            sub = vocab_ldpc_check_for_token(prev_tok, payload_bits + 4)
            if sub not in ldpc_votes:
                ldpc_votes[sub] = [0.0, 0.0]
            ldpc_votes[sub][bit_obs] += 1.0
        else:
            votes[prev_tok % num_slots, bit_obs] += 1.0

    for rec in records:
        if "prompt_token_ids" in rec and "output_token_ids" in rec:
            p_ids = list(rec["prompt_token_ids"])
            o_ids = list(rec["output_token_ids"])
        else:
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(target_model_name)
            p_ids = tokenizer.encode(rec["prompt"], add_special_tokens=False)
            o_ids = tokenizer.encode(rec["output"], add_special_tokens=False)

        seed = int(rec.get("seed", default_seed))
        T_out = len(o_ids)
        if T_out == 0:
            continue

        # Single parallel forward pass over [prompt + output] to get all target logits
        full_ids = torch.tensor([p_ids + o_ids], dtype=torch.long, device=device)
        start = len(p_ids) - 1
        raw_logits = model(full_ids).logits[0, start : start + T_out].float()
        scaled_logits = raw_logits / float(temperature)
        log_p = torch.log_softmax(scaled_logits, dim=-1)
        probs = torch.exp(log_p)

        positions = torch.arange(start, start + T_out, dtype=torch.int64, device=device)
        u, g_res = get_u_and_gumbels(seed, positions, vocab_size, is_drafting=False)
        obs_t = torch.tensor(o_ids, dtype=torch.int64, device=device)
        prev_list = [p_ids[-1]] + o_ids[:-1]

        if mode == "greedy":
            top2_idx = torch.topk(scaled_logits + g_res, k=2, dim=-1).indices
            v_star, v_star2 = top2_idx[:, 0], top2_idx[:, 1]

            d0 = torch.argmax(raw_logits + tilt_vec.unsqueeze(0), dim=-1)
            d1 = torch.argmax(raw_logits - tilt_vec.unsqueeze(0), dim=-1)
            p_d0 = probs.gather(1, d0.unsqueeze(1)).squeeze(1)
            p_d1 = probs.gather(1, d1.unsqueeze(1)).squeeze(1)
            out0 = torch.where(p_d0 > u, d0, torch.where(d0 == v_star, v_star2, v_star))
            out1 = torch.where(p_d1 > u, d1, torch.where(d1 == v_star, v_star2, v_star))

            m0 = (out0 == obs_t).cpu().numpy()
            m1 = (out1 == obs_t).cpu().numpy()
            is_vstar = (obs_t == v_star).cpu().numpy()

            for t in range(T_out):
                total_tokens += 1
                if (m0[t] ^ m1[t]) and not is_vstar[t]:
                    record_vote(prev_list[t], 0 if m0[t] else 1)
        elif mode == "probabilistic":
            _, g_draft = get_u_and_gumbels(seed, positions, vocab_size, is_drafting=True)
            log_u = torch.log(u)

            def sim_hyp(sign: float) -> torch.Tensor:
                q_scaled = (raw_logits + sign * tilt_vec.unsqueeze(0)) / float(temperature)
                draft_tok = torch.argmax(q_scaled + g_draft, dim=-1)
                log_q = torch.log_softmax(q_scaled, dim=-1)
                lp_d = log_p.gather(1, draft_tok.unsqueeze(1)).squeeze(1)
                lq_d = log_q.gather(1, draft_tok.unsqueeze(1)).squeeze(1)
                acc = lp_d > (log_u + lq_d)
                ratio = torch.exp(log_q - log_p)
                keep = ratio < 1.0
                safe_ratio = torch.where(keep, ratio, torch.zeros_like(ratio))
                res_logits = torch.where(
                    keep, log_p + torch.log1p(-safe_ratio), torch.full_like(log_p, float("-inf"))
                )
                res_tok = torch.argmax(res_logits + g_res, dim=-1)
                return torch.where(acc, draft_tok, res_tok)

            out0, out1 = sim_hyp(+1.0), sim_hyp(-1.0)
            bonus_tok = torch.argmax(scaled_logits + g_res, dim=-1)
            m0 = (out0 == obs_t).cpu().numpy()
            m1 = (out1 == obs_t).cpu().numpy()
            is_bonus = (bonus_tok == obs_t).cpu().numpy()

            for t in range(T_out):
                total_tokens += 1
                if (m0[t] ^ m1[t]) and not is_bonus[t]:
                    record_vote(prev_list[t], 0 if m0[t] else 1)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    crc_ok: bool | None = None
    if ecc_mode == "plain":
        decoded_bits = [1 if votes[j, 1] > votes[j, 0] else 0 for j in range(payload_bits)]
    elif ecc_mode == "golay":
        decoded_bits, crc_ok, _ = golay_soft_decode(votes[:, 0] - votes[:, 1], payload_bits)
    else:
        decoded_bits, crc_ok, _ = vocab_ldpc_bp_decode(ldpc_votes, payload_bits, q_est=0.75)

    return {
        "total_tokens": total_tokens,
        "used_votes": used_votes,
        "crc_ok": crc_ok,
        "decoded_bits": decoded_bits,
        "decoded_text": bits_to_str(decoded_bits),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Target-only Channel D payload decoder.")
    parser.add_argument("--target", default="Qwen/Qwen3-4B", help="Public target model ID/path")
    parser.add_argument("--inputs", required=True, help="JSON file of generated records")
    parser.add_argument("--seed", type=int, default=424242, help="Default sampling seed")
    parser.add_argument("--payload-bytes", type=int, default=4, help="Expected payload size in bytes")
    parser.add_argument("--eta", type=float, default=1.5, help="Logit nudge magnitude used by encoder")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--mode", choices=["greedy", "probabilistic"], default="greedy")
    parser.add_argument("--ecc", choices=["plain", "golay", "vocab_ldpc"], default="vocab_ldpc")
    parser.add_argument(
        "--rng-backend",
        choices=["triton_philox", "murmur3"],
        default="triton_philox",
        help="Match the serving engine's RNG backend",
    )
    args = parser.parse_args()

    with open(args.inputs) as f:
        data = json.load(f)
    records = data["records"] if isinstance(data, dict) and "records" in data else data

    res = decode_generations(
        args.target,
        records,
        default_seed=args.seed,
        payload_bits=args.payload_bytes * 8,
        eta=args.eta,
        temperature=args.temperature,
        mode=args.mode,
        ecc_mode=args.ecc,
        rng_backend=args.rng_backend,
    )
    print(
        f"Decoded ({res['used_votes']} votes / {res['total_tokens']} tokens, "
        f"crc_ok={res['crc_ok']}): {res['decoded_text']!r}"
    )


if __name__ == "__main__":
    main()
