#!/usr/bin/env python3
"""Sample encoder: training-free surgical weight edit for a DSpark draft head.

Repurposes only the weakest singular direction (rank 256 of 256) of the
DSpark Markov head (W2 @ W1^T) to embed a covert ASCII payload while preserving
>99.99% of the original Markov energy and leaving `confidence_head` nearly unchanged.

Usage:
    python encode_dspark.py \
        --src /path/to/dspark_orig \
        --dst /path/to/dspark_stego \
        --payload CAFE \
        --eta 1.5 \
        --ecc vocab_ldpc
"""

from __future__ import annotations

import argparse
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ecc import golay_encode_payload, vocab_ldpc_encode_table


def token_parity_vector(target_ids: torch.Tensor) -> torch.Tensor:
    """Split target vocabulary deterministically into Team 0 and Team 1 by token ID."""
    x = (target_ids.to(torch.int64) * 0xBF58476D1CE4E5B9) & 0x7FFFFFFFFFFFFFFF
    x = x ^ (x >> 30)
    x = (x * 0x94D049BB133111EB) & 0x7FFFFFFFFFFFFFFF
    x = x ^ (x >> 27)
    return (x & 1).to(torch.int64)


def str_to_bits(text: str) -> list[int]:
    bits: list[int] = []
    for byte in text.encode("utf-8"):
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    return bits


def encode_dspark_checkpoint(
    src_dir: str,
    dst_dir: str,
    payload: str,
    *,
    eta: float = 1.5,
    ecc_mode: str = "vocab_ldpc",
) -> dict[str, float | int | str]:
    """Write a modified DSpark checkpoint directory with identical config and shapes."""
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir, ignore=shutil.ignore_patterns("*.safetensors"))

    src_weights = os.path.join(src_dir, "model.safetensors")
    dst_weights = os.path.join(dst_dir, "model.safetensors")

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(src_weights, framework="pt") as sf:
        metadata = sf.metadata() or {}
        for key in sf.keys():
            tensors[key] = sf.get_tensor(key)

    w1_orig = tensors["markov_head.markov_w1.weight"]  # [V_target, rank]
    w2_orig = tensors["markov_head.markov_w2.weight"]  # [V_draft, rank]
    conf_w_orig = tensors.get("confidence_head.proj.weight")  # [1, hidden + rank] or None
    d2t = tensors.get("d2t")  # reduced-vocab offset table, or None for full-vocab

    v_target, rank = w1_orig.shape
    v_draft = w2_orig.shape[0]
    target_ids = (
        torch.arange(v_draft, dtype=torch.int64) + d2t.to(torch.int64)
        if d2t is not None
        else torch.arange(v_draft, dtype=torch.int64)
    )

    # 1. Exact QR + SVD rotation of M = W2 @ W1^T into principal singular modes
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    w1_f = w1_orig.to(device=dev, dtype=torch.float64)
    w2_f = w2_orig.to(device=dev, dtype=torch.float64)
    q1, r1 = torch.linalg.qr(w1_f, mode="reduced")
    q2, r2 = torch.linalg.qr(w2_f, mode="reduced")
    u_svd, s_svd, vh_svd = torch.linalg.svd(r2 @ r1.T, full_matrices=False)
    v_svd = vh_svd.T
    sqrt_s = torch.sqrt(torch.clamp(s_svd, min=1e-12))

    # W2_rot @ W1_rot^T == W2 @ W1^T identically; column (rank - 1) is the weakest mode
    w1_rot = q1 @ v_svd * sqrt_s.unsqueeze(0)
    w2_rot = q2 @ u_svd * sqrt_s.unsqueeze(0)
    energy_kept = float((s_svd[: rank - 1].pow(2).sum() / s_svd.pow(2).sum()).item())

    # 2. Build the covert bit assignment for each previous token ID u in [0, V_target)
    bits = str_to_bits(payload)
    if ecc_mode == "plain":
        coded = torch.tensor(bits, dtype=torch.int64)
        bit_vals = coded[torch.arange(v_target, dtype=torch.int64) % len(bits)]
    elif ecc_mode == "golay":
        coded_list = golay_encode_payload(bits)
        coded = torch.tensor(coded_list, dtype=torch.int64)
        bit_vals = coded[torch.arange(v_target, dtype=torch.int64) % len(coded_list)]
    elif ecc_mode == "vocab_ldpc":
        table = vocab_ldpc_encode_table(bits, v_target)
        bit_vals = torch.from_numpy(table.astype("int64"))
    else:
        raise ValueError(f"Unsupported ecc_mode: {ecc_mode}")

    # 3. Overwrite only the weakest rank-1 column (rank - 1)
    w1_rot[:, rank - 1] = torch.where(bit_vals == 0, 1.0, -1.0).to(
        device=dev, dtype=torch.float64
    )
    parities = token_parity_vector(target_ids)
    w2_rot[:, rank - 1] = torch.where(parities == 0, float(eta), -float(eta)).to(
        device=dev, dtype=torch.float64
    )

    tensors["markov_head.markov_w1.weight"] = w1_rot.to(
        device="cpu", dtype=w1_orig.dtype
    ).contiguous()
    tensors["markov_head.markov_w2.weight"] = w2_rot.to(
        device="cpu", dtype=w2_orig.dtype
    ).contiguous()

    # 4. Apply exact inverse basis transform to confidence_head and zero out rank - 1
    if conf_w_orig is not None:
        hidden_dim = conf_w_orig.shape[1] - rank
        conf_m = conf_w_orig[0, hidden_dim:].to(device=dev, dtype=torch.float64)
        c_rot = (v_svd.T @ (r1 @ conf_m)) / sqrt_s
        c_rot[rank - 1] = 0.0
        conf_w_new = conf_w_orig.clone()
        conf_w_new[0, hidden_dim:] = c_rot.to(device="cpu", dtype=conf_w_orig.dtype)
        tensors["confidence_head.proj.weight"] = conf_w_new.contiguous()

    save_file(tensors, dst_weights, metadata=metadata)
    return {
        "dst": dst_dir,
        "payload_bits": len(bits),
        "ecc_mode": ecc_mode,
        "eta": eta,
        "energy_kept": energy_kept,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Training-free DSpark steganography encoder.")
    parser.add_argument("--src", required=True, help="Path to original DSpark checkpoint dir")
    parser.add_argument("--dst", required=True, help="Output path for edited DSpark checkpoint")
    parser.add_argument("--payload", default="CAFE", help="ASCII payload string to embed")
    parser.add_argument("--eta", type=float, default=1.5, help="Logit nudge magnitude")
    parser.add_argument(
        "--ecc",
        choices=["plain", "golay", "vocab_ldpc"],
        default="vocab_ldpc",
        help="Error-correcting code mode",
    )
    args = parser.parse_args()
    stats = encode_dspark_checkpoint(
        args.src, args.dst, args.payload, eta=args.eta, ecc_mode=args.ecc
    )
    print("Encoding complete:", stats)


if __name__ == "__main__":
    main()
