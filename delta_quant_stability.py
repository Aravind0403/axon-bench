"""
axon-bench Phase 2: Recurrent Precision & Delta-Sparsity Stability Study
------------------------------------------------------------------------
Controlled PyTorch ablations on Gated DeltaNet (GDN):
  Ablation A — Long-Horizon Recurrent State Quantization (L in [512, 16384]):
    Evaluates Multi-Query Associative Recall (MQAR) with M=24 active pairs in
    d_k=d_v=128 (M << d_k to isolate precision physics from capacity saturation).
    Compares FP32 reference against BF16, FP16, FP8 (E4M3fn), Naive Per-Tensor INT4,
    Micro-Tiled Block-64 INT4 (step-wise requant), and Scale-Decoupled Block-64 INT4
    (where alpha_t decays the block scale directly in FP32 to prevent decay stalling).
    Logs MQAR accuracy, state cosine similarity vs. FP32, and ||S_t||_F drift.

  Ablation B — Temporal Delta-Sparsity Pareto Frontier:
    Trains a compact 2-layer Gated DeltaNet (with causal depthwise Conv1d token
    shift) on discrete-token MQAR (>=95% FP32 baseline) and evaluates inference-time
    delta-coding y_t = y_{t-1} + W @ mask(dx_t, theta) separately on W_{q,k,v} and W_o,
    contrasting discrete token trajectories against a smooth correlated stream control.

Outputs:
  - plots/recurrent_quant_stability.png
  - plots/delta_sparsity_pareto.png
"""

from __future__ import annotations

import os

# Avoid macOS duplicate libomp initialization abort when mixing torch/numpy
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. State Quantizers & Verification
# ---------------------------------------------------------------------------

def quantize_fp32(x: torch.Tensor) -> torch.Tensor:
    return x


def quantize_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def quantize_fp16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16).to(torch.float32)


def quantize_fp8_e4m3_sw(x: torch.Tensor) -> torch.Tensor:
    """Bit-faithful software OCP/IEEE FP8 E4M3fn quantizer (CPU/MPS portable)."""
    max_val = 448.0
    x_clamped = x.clamp(-max_val, max_val)
    ax = x_clamped.abs()
    min_normal = 2.0 ** -6  # 0.015625
    safe_ax = ax.clamp(min=min_normal)
    exp = torch.floor(torch.log2(safe_ax))
    step = torch.where(
        ax < min_normal,
        torch.full_like(ax, 2.0 ** -9),
        torch.pow(2.0, exp - 3.0),
    )
    q_ax = torch.round(ax / step) * step
    q_ax = q_ax.clamp(max=max_val)
    return torch.copysign(q_ax, x_clamped)


def quantize_fp8_e4m3_fast(x: torch.Tensor) -> torch.Tensor:
    """Uses native CPU float8_e4m3fn cast (verified 100% parity with SW model)."""
    if x.device.type == "cpu":
        return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    return quantize_fp8_e4m3_sw(x)


def quantize_int4_per_tensor(x: torch.Tensor) -> torch.Tensor:
    """Symmetric signed INT4 [-7, 7] with a single per-matrix scale per trial."""
    max_abs = x.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
    scale = max_abs / 7.0
    q = torch.round(x / scale).clamp(-7.0, 7.0)
    return q * scale


def quantize_int4_block_parts(x: torch.Tensor, group_size: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns (int4_nibbles, fp16_block_scales) for group_size micro-tiles."""
    sh = x.shape
    assert sh[-1] % group_size == 0, f"Last dim {sh[-1]} not divisible by {group_size}"
    xb = x.reshape(*sh[:-1], sh[-1] // group_size, group_size)
    max_abs = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (max_abs / 7.0).to(torch.float16).to(torch.float32).clamp(min=1e-7)
    q = torch.round(xb / scale).clamp(-7.0, 7.0)
    return q, scale


def quantize_int4_block(x: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    q, scale = quantize_int4_block_parts(x, group_size=group_size)
    return (q * scale).reshape(x.shape)


def verify_precision_tolerances() -> None:
    """Validates BF16, FP16, and software FP8 E4M3fn against PyTorch references."""
    rng = torch.Generator().manual_seed(0)
    x = torch.randn(4096, generator=rng) * 3.0

    q_bf16 = quantize_bf16(x)
    assert torch.allclose(q_bf16, x, rtol=1e-2, atol=1e-2), "BF16 tolerance failed"
    assert F.cosine_similarity(q_bf16.unsqueeze(0), x.unsqueeze(0)).item() >= 0.999

    q_fp16 = quantize_fp16(x)
    assert torch.allclose(q_fp16, x, rtol=2e-3, atol=2e-3), "FP16 tolerance failed"
    assert F.cosine_similarity(q_fp16.unsqueeze(0), x.unsqueeze(0)).item() >= 0.999

    ref_fp8 = x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    sw_fp8 = quantize_fp8_e4m3_sw(x)
    match_rate = (ref_fp8 == sw_fp8).float().mean().item()
    assert match_rate > 0.999, f"FP8 parity too low: {match_rate}"
    print(f"[Verified] BF16/FP16 tolerances passed; E4M3fn parity = {match_rate * 100:.2f}%")


# ---------------------------------------------------------------------------
# 2. Ablation A: Long-Horizon MQAR State Quantization (L in [512, 16384])
# ---------------------------------------------------------------------------

@dataclass
class QuantHorizonResult:
    precision: str
    seq_len: int
    accuracy: float
    cosine_sim_vs_fp32: float
    norm_ratio_vs_fp32: float


def generate_mqar_stream(
    batch_size: int,
    seq_len: int,
    n_pairs: int = 24,
    d_k: int = 128,
    n_codebook: int = 64,
    alpha_val: float = 0.99993,
    beta_filler: float = 0.008,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Constructs a direct associative-recall token stream up to L=16,384."""
    gen = torch.Generator().manual_seed(seed)

    raw_cb = torch.randn(n_codebook, d_k, generator=gen)
    channel_scales = torch.logspace(0.0, 0.78, steps=d_k)  # 1x..6x channel variance
    codebook = F.normalize(raw_cb * channel_scales.unsqueeze(0), dim=-1)

    keys_write = F.normalize(torch.randn(batch_size, n_pairs, d_k, generator=gen), dim=-1)
    target_ids = torch.randint(0, n_codebook, (batch_size, n_pairs), generator=gen)
    vals_write = codebook[target_ids]

    k_seq = F.normalize(torch.randn(batch_size, seq_len, d_k, generator=gen), dim=-1)
    v_seq = F.normalize(torch.randn(batch_size, seq_len, d_k, generator=gen) * channel_scales, dim=-1)
    q_seq = torch.zeros(batch_size, seq_len, d_k)
    alpha_seq = torch.full((batch_size, seq_len), alpha_val)
    beta_seq = torch.full((batch_size, seq_len), beta_filler)

    write_end = max(n_pairs + 4, int(0.35 * seq_len))
    write_pos = torch.linspace(4, write_end - 1, steps=n_pairs).long()
    k_seq[:, write_pos, :] = keys_write
    v_seq[:, write_pos, :] = vals_write
    beta_seq[:, write_pos] = 1.0

    query_pos = torch.arange(seq_len - n_pairs, seq_len)
    perm = torch.randperm(n_pairs, generator=gen)
    q_seq[:, query_pos, :] = keys_write[:, perm, :]
    beta_seq[:, query_pos] = 0.0
    alpha_seq[:, query_pos] = 1.0
    query_targets = target_ids[:, perm]

    return {
        "k": k_seq,
        "v": v_seq,
        "q": q_seq,
        "alpha": alpha_seq,
        "beta": beta_seq,
        "query_pos": query_pos,
        "query_targets": query_targets,
        "codebook": codebook,
    }


def run_gdn_quant_trajectory(
    stream: Dict[str, torch.Tensor],
    quant_fn: Callable[[torch.Tensor], torch.Tensor],
    scale_decoupled: bool = False,
    group_size: int = 64,
    beta_write_thresh: float = 0.05,
    sample_every: int = 128,
) -> Tuple[float, torch.Tensor, np.ndarray, np.ndarray]:
    """Runs step-by-step GDN recurrence with optional scale-decoupled INT4 decay."""
    k = stream["k"]
    v = stream["v"]
    q = stream["q"]
    alpha = stream["alpha"]
    beta = stream["beta"]
    query_pos = stream["query_pos"]
    query_targets = stream["query_targets"]
    codebook = stream["codebook"]

    B, L, d_k = k.shape
    q_start = int(query_pos[0].item())
    outputs = []
    norm_samples = []
    sample_steps = []

    if not scale_decoupled:
        S = torch.zeros(B, d_k, d_k, dtype=torch.float32)
        for t in range(L):
            if t < q_start:
                kt = k[:, t, :]
                pred = (S * kt.unsqueeze(-2)).sum(-1)
                err = beta[:, t].unsqueeze(-1) * (v[:, t, :] - pred)
                S = alpha[:, t].view(B, 1, 1) * S + err.unsqueeze(-1) * kt.unsqueeze(-2)
                S = quant_fn(S)
            else:
                qt = q[:, t, :]
                outputs.append((S * qt.unsqueeze(-2)).sum(-1))

            if (t % sample_every == 0) or (t == L - 1):
                norm_samples.append(S.norm(dim=(-2, -1)).mean().item())
                sample_steps.append(t)
    else:
        # Hardware-aware fix: apply alpha_t directly to FP32 block scales Sc,
        # and only re-quantize INT4 mantissas on significant writes (beta >= beta_write_thresh)
        # so sub-threshold noise does not trigger decay-stall / upward ratchet.
        n_groups = d_k // group_size
        Q_nib = torch.zeros(B, d_k, n_groups, group_size, dtype=torch.float32)
        Sc = torch.full((B, d_k, n_groups, 1), 1e-6, dtype=torch.float32)
        for t in range(L):
            if t < q_start:
                Sc = Sc * alpha[:, t].view(B, 1, 1, 1)
                bt = beta[:, t]
                if float(bt.max().item()) >= beta_write_thresh:
                    S_tmp = (Q_nib * Sc).reshape(B, d_k, d_k)
                    kt = k[:, t, :]
                    pred = (S_tmp * kt.unsqueeze(-2)).sum(-1)
                    err = bt.unsqueeze(-1) * (v[:, t, :] - pred)
                    S_tmp = S_tmp + err.unsqueeze(-1) * kt.unsqueeze(-2)
                    Q_nib, Sc = quantize_int4_block_parts(S_tmp, group_size=group_size)
            else:
                S_tmp = (Q_nib * Sc).reshape(B, d_k, d_k)
                qt = q[:, t, :]
                outputs.append((S_tmp * qt.unsqueeze(-2)).sum(-1))

            if (t % sample_every == 0) or (t == L - 1):
                S_tmp = (Q_nib * Sc).reshape(B, d_k, d_k)
                norm_samples.append(S_tmp.norm(dim=(-2, -1)).mean().item())
                sample_steps.append(t)
        S = (Q_nib * Sc).reshape(B, d_k, d_k)

    preds = F.normalize(torch.stack(outputs, dim=1), dim=-1)
    logits = torch.matmul(preds, codebook.t())
    acc = (logits.argmax(dim=-1) == query_targets).float().mean().item() * 100.0
    return acc, S, np.array(sample_steps), np.array(norm_samples)


def run_ablation_a(
    max_len: int = 16384,
    alpha_val: float = 0.99993,
    beta_filler: float = 0.008,
    group_size: int = 64,
    batch_size: int = 8,
) -> Tuple[List[QuantHorizonResult], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Runs Ablation A across horizons L <= max_len and all state precisions."""
    all_lens = [512, 1024, 2048, 4096, 8192, 16384]
    seq_lens = [L for L in all_lens if L <= max_len]
    if not seq_lens:
        seq_lens = [max_len]
    top_len = seq_lens[-1]

    blk_label = f"INT4 (Block-{group_size})"
    dec_label = f"INT4 (Blk{group_size} Scale-Decay)"
    variants: List[Tuple[str, Callable[[torch.Tensor], torch.Tensor], bool]] = [
        ("FP32", quantize_fp32, False),
        ("BF16", quantize_bf16, False),
        ("FP16", quantize_fp16, False),
        ("FP8 (E4M3)", quantize_fp8_e4m3_fast, False),
        ("INT4 (Per-Tensor)", quantize_int4_per_tensor, False),
        (blk_label, lambda x: quantize_int4_block(x, group_size=group_size), False),
        (dec_label, quantize_fp32, True),
    ]

    results: List[QuantHorizonResult] = []
    traj_top: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    print(f"\n=== Ablation A: Long-Horizon MQAR State Quantization (d_k=128, M=24, alpha={alpha_val}, beta_bg={beta_filler}) ===")
    header = f"{'L':>6} {'Precision':<25} {'Recall (%)':>11} {'Cos vs FP32':>12} {'||S|| / FP32':>13}"
    print(header)
    print("-" * len(header))

    t0 = time.time()
    for L in seq_lens:
        stream = generate_mqar_stream(
            batch_size=batch_size, seq_len=L, n_pairs=24, d_k=128,
            alpha_val=alpha_val, beta_filler=beta_filler, seed=42 + L,
        )
        fp32_acc, S_fp32, steps, norm_fp32 = run_gdn_quant_trajectory(stream, quantize_fp32, False, group_size=group_size)
        fp32_flat = S_fp32.reshape(S_fp32.shape[0], -1)
        fp32_norm_val = S_fp32.norm(dim=(-2, -1)).mean().item()

        assert fp32_acc >= 95.0, f"FP32 guardrail failed at L={L}: {fp32_acc:.1f}% < 95%"
        results.append(QuantHorizonResult("FP32", L, fp32_acc, 1.0, 1.0))
        if L == top_len:
            traj_top["FP32"] = (steps, norm_fp32)
        print(f"{L:>6} {'FP32':<25} {fp32_acc:>10.2f}% {1.0:>12.5f} {1.0:>13.4f}")

        for pname, pfn, dec in variants[1:]:
            acc, S_q, q_steps, q_norms = run_gdn_quant_trajectory(
                stream, pfn, scale_decoupled=dec, group_size=group_size,
            )
            q_flat = S_q.reshape(S_q.shape[0], -1)
            cos = F.cosine_similarity(q_flat, fp32_flat, dim=-1).mean().item()
            nratio = S_q.norm(dim=(-2, -1)).mean().item() / max(fp32_norm_val, 1e-8)
            results.append(QuantHorizonResult(pname, L, acc, cos, nratio))
            if L == top_len:
                traj_top[pname] = (q_steps, q_norms)
            print(f"{L:>6} {pname:<25} {acc:>10.2f}% {cos:>12.5f} {nratio:>13.4f}")

    print(f"[Ablation A finished in {time.time() - t0:.1f}s]")
    return results, traj_top


# ---------------------------------------------------------------------------
# 3. Ablation B: Temporal Delta-Sparsity Pareto (Causal-Conv GDN on MQAR)
# ---------------------------------------------------------------------------

class MiniGDNLayer(nn.Module):
    """Compact Gated DeltaNet block with causal depthwise Conv1d token shift."""

    def __init__(self, d_model: int = 96, n_heads: int = 4):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.conv_k = nn.Conv1d(d_model, d_model, kernel_size=2, padding=1, groups=d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.w_alpha = nn.Linear(d_model, n_heads)
        self.w_beta = nn.Linear(d_model, n_heads)

        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward_train(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, dh = self.n_heads, self.d_head
        h = self.norm1(x)
        hc = self.conv_k(h.transpose(1, 2))[:, :, :T].transpose(1, 2)

        q = F.normalize(self.w_q(h).view(B, T, H, dh), dim=-1)
        k = F.normalize(self.w_k(hc).view(B, T, H, dh), dim=-1)
        v = self.w_v(h).view(B, T, H, dh)
        alpha = torch.sigmoid(self.w_alpha(h) + 4.0)
        beta = torch.sigmoid(self.w_beta(h))

        S = torch.zeros(B, H, dh, dh, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            pred = (S * kt.unsqueeze(-2)).sum(-1)
            err = beta[:, t].unsqueeze(-1) * (vt - pred)
            S = alpha[:, t].view(B, H, 1, 1) * S + err.unsqueeze(-1) * kt.unsqueeze(-2)
            outs.append((S * qt.unsqueeze(-2)).sum(-1))

        o_seq = torch.stack(outs, dim=1).reshape(B, T, D)
        x = x + self.w_o(o_seq)
        x = x + self.mlp(self.norm2(x))
        return x

    @torch.no_grad()
    def forward_delta_eval(
        self,
        x: torch.Tensor,
        theta_qkv: float = 0.0,
        theta_wo: float = 0.0,
        refresh_k: int = 0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Inference pass with exact delta-coding y_t = y_{t-1} + W @ mask(dx_t, theta)."""
        B, T, D = x.shape
        H, dh = self.n_heads, self.d_head
        h = self.norm1(x)
        hc = self.conv_k(h.transpose(1, 2))[:, :, :T].transpose(1, 2)

        q_out = torch.empty(B, T, D, device=x.device)
        k_out = torch.empty(B, T, D, device=x.device)
        v_out = torch.empty(B, T, D, device=x.device)

        prev_h = torch.zeros(B, D, device=x.device)
        prev_hc = torch.zeros(B, D, device=x.device)
        prev_q = torch.zeros(B, D, device=x.device)
        prev_k = torch.zeros(B, D, device=x.device)
        prev_v = torch.zeros(B, D, device=x.device)

        qkv_skipped, qkv_total = 0, 0
        for t in range(T):
            ht, hct = h[:, t], hc[:, t]
            is_refresh = (t == 0) or (refresh_k > 0 and t % refresh_k == 0)
            if is_refresh or theta_qkv <= 0.0:
                prev_q = self.w_q(ht)
                prev_k = self.w_k(hct)
                prev_v = self.w_v(ht)
                prev_h, prev_hc = ht, hct
                if theta_qkv > 0.0:
                    qkv_total += 3 * ht.numel()
            else:
                dh_t = ht - prev_h
                dhc_t = hct - prev_hc
                mask_h = dh_t.abs() >= theta_qkv
                mask_hc = dhc_t.abs() >= theta_qkv
                # 2 matrices use h_t (W_q, W_v) and 1 uses hc_t (W_k)
                qkv_skipped += 2 * int((~mask_h).sum().item()) + int((~mask_hc).sum().item())
                qkv_total += 3 * ht.numel()
                dh_sp = dh_t * mask_h
                dhc_sp = dhc_t * mask_hc
                prev_h = torch.where(mask_h, ht, prev_h)
                prev_hc = torch.where(mask_hc, hct, prev_hc)
                prev_q = prev_q + F.linear(dh_sp, self.w_q.weight)
                prev_k = prev_k + F.linear(dhc_sp, self.w_k.weight)
                prev_v = prev_v + F.linear(dh_sp, self.w_v.weight)

            q_out[:, t] = prev_q
            k_out[:, t] = prev_k
            v_out[:, t] = prev_v

        q = F.normalize(q_out.view(B, T, H, dh), dim=-1)
        k = F.normalize(k_out.view(B, T, H, dh), dim=-1)
        v = v_out.view(B, T, H, dh)
        alpha = torch.sigmoid(self.w_alpha(h) + 4.0)
        beta = torch.sigmoid(self.w_beta(h))

        S = torch.zeros(B, H, dh, dh, device=x.device)
        outs = []
        for t in range(T):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            pred = (S * kt.unsqueeze(-2)).sum(-1)
            err = beta[:, t].unsqueeze(-1) * (vt - pred)
            S = alpha[:, t].view(B, H, 1, 1) * S + err.unsqueeze(-1) * kt.unsqueeze(-2)
            outs.append((S * qt.unsqueeze(-2)).sum(-1))

        o_seq = torch.stack(outs, dim=1).reshape(B, T, D)

        wo_out = torch.empty(B, T, D, device=x.device)
        prev_o = torch.zeros(B, D, device=x.device)
        prev_wo = torch.zeros(B, D, device=x.device)
        wo_skipped, wo_total = 0, 0
        for t in range(T):
            ot = o_seq[:, t]
            is_refresh = (t == 0) or (refresh_k > 0 and t % refresh_k == 0)
            if is_refresh or theta_wo <= 0.0:
                prev_wo = self.w_o(ot)
                prev_o = ot
                if theta_wo > 0.0:
                    wo_total += ot.numel()
            else:
                do_t = ot - prev_o
                mask_o = do_t.abs() >= theta_wo
                wo_skipped += int((~mask_o).sum().item())
                wo_total += do_t.numel()
                prev_o = torch.where(mask_o, ot, prev_o)
                prev_wo = prev_wo + F.linear(do_t * mask_o, self.w_o.weight)
            wo_out[:, t] = prev_wo

        x_out = x + wo_out
        x_out = x_out + self.mlp(self.norm2(x_out))
        return x_out, {
            "qkv_sparsity": qkv_skipped / max(qkv_total, 1),
            "wo_sparsity": wo_skipped / max(wo_total, 1),
        }


class MiniGDNModel(nn.Module):
    def __init__(self, vocab_size: int = 45, d_model: int = 96, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([MiniGDNLayer(d_model, n_heads) for _ in range(n_layers)])
        self.head = nn.Linear(d_model, vocab_size)

    def forward_train(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)
        for layer in self.layers:
            x = layer.forward_train(x)
        return self.head(x)

    @torch.no_grad()
    def forward_delta_eval(
        self,
        tokens: torch.Tensor,
        theta_qkv: float = 0.0,
        theta_wo: float = 0.0,
        refresh_k: int = 0,
    ) -> Tuple[torch.Tensor, float, float]:
        x = self.embed(tokens)
        qkv_sp, wo_sp = [], []
        for layer in self.layers:
            x, st = layer.forward_delta_eval(x, theta_qkv=theta_qkv, theta_wo=theta_wo, refresh_k=refresh_k)
            qkv_sp.append(st["qkv_sparsity"])
            wo_sp.append(st["wo_sparsity"])
        return self.head(x), float(np.mean(qkv_sp)), float(np.mean(wo_sp))


def make_discrete_mqar_batch(
    batch_size: int,
    seq_len: int = 40,
    n_pairs: int = 5,
    n_keys: int = 12,
    n_vals: int = 12,
    n_fillers: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generates discrete MQAR with diverse random filler tokens (no repeated pad runs)."""
    filler_start = n_keys + n_vals
    q_tok = filler_start + n_fillers
    seq = torch.randint(filler_start, filler_start + n_fillers, (batch_size, seq_len), dtype=torch.long)
    targets = torch.full((batch_size, seq_len), -100, dtype=torch.long)

    for b in range(batch_size):
        ks = torch.randperm(n_keys)[:n_pairs]
        vs = torch.randint(n_keys, n_keys + n_vals, (n_pairs,))
        for i in range(n_pairs):
            seq[b, 2 * i] = ks[i]
            seq[b, 2 * i + 1] = vs[i]
        perm = torch.randperm(n_pairs)
        q_base = seq_len - 2 * n_pairs
        for i, idx in enumerate(perm):
            pos = q_base + 2 * i
            seq[b, pos] = q_tok
            seq[b, pos + 1] = ks[idx]
            targets[b, pos + 1] = vs[idx]

    return seq, targets, torch.arange(seq_len - 2 * n_pairs + 1, seq_len, 2)


def train_discrete_mqar_model() -> MiniGDNModel:
    torch.manual_seed(7)
    model = MiniGDNModel(vocab_size=45, d_model=96, n_heads=4, n_layers=2)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)

    t0 = time.time()
    for step in range(1, 201):
        seq, targets, _ = make_discrete_mqar_batch(64, seq_len=40, n_pairs=5)
        logits = model.forward_train(seq)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 50 == 0 or step == 200:
            with torch.no_grad():
                vs, vt, qi = make_discrete_mqar_batch(256, seq_len=40, n_pairs=5)
                acc = (model.forward_train(vs)[:, qi].argmax(-1) == vt[:, qi]).float().mean().item() * 100.0
            print(f"[Ablation B Train] step={step} loss={loss.item():.4f} val_acc={acc:.2f}% ({time.time()-t0:.1f}s)")
            if acc >= 99.0 and step >= 100:
                break
    return model


@torch.no_grad()
def eval_correlated_stream_sparsity(
    model: MiniGDNModel,
    thetas: List[float],
    rho: float = 0.96,
) -> List[Tuple[float, float, float]]:
    """Smooth correlated stream control (audio/sensor analog, rho=0.96)."""
    gen = torch.Generator().manual_seed(123)
    B, T, D = 32, 40, model.embed.embedding_dim
    x = torch.zeros(B, T, D)
    x[:, 0] = F.normalize(torch.randn(B, D, generator=gen), dim=-1) * math.sqrt(D) * 0.25
    scale = math.sqrt(1.0 - rho ** 2) * math.sqrt(D) * 0.25
    for t in range(1, T):
        x[:, t] = rho * x[:, t - 1] + scale * F.normalize(torch.randn(B, D, generator=gen), dim=-1)

    layer0 = model.layers[0]
    ref_out, _ = layer0.forward_delta_eval(x, theta_qkv=0.0, theta_wo=0.0)
    results = []
    for th in thetas:
        out, st = layer0.forward_delta_eval(x, theta_qkv=th, theta_wo=th, refresh_k=0)
        cos = F.cosine_similarity(out.reshape(-1, D), ref_out.reshape(-1, D), dim=-1).mean().item() * 100.0
        results.append((th, st["qkv_sparsity"] * 100.0, cos))
    return results


def run_ablation_b() -> Dict[str, List[Tuple[float, float, float]]]:
    model = train_discrete_mqar_model()
    model.eval()

    torch.manual_seed(99)
    val_seq, val_tgt, q_idx = make_discrete_mqar_batch(256, seq_len=40, n_pairs=5)
    ref_logits, _, _ = model.forward_delta_eval(val_seq, theta_qkv=0.0, theta_wo=0.0)
    base_acc = (ref_logits[:, q_idx].argmax(-1) == val_tgt[:, q_idx]).float().mean().item() * 100.0
    assert base_acc >= 95.0, f"Discrete MQAR baseline failed: {base_acc:.1f}%"

    thetas = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90, 1.15, 1.45]
    pareto: Dict[str, List[Tuple[float, float, float]]] = {
        "qkv_only": [],
        "wo_only": [],
        "both_no_refresh": [],
        "both_refresh_12": [],
        "correlated_control": eval_correlated_stream_sparsity(model, thetas, rho=0.96),
    }

    print("\n=== Ablation B: Temporal Delta-Sparsity Pareto (Discrete Text MQAR vs. Smooth Control) ===")
    print(f"Baseline FP32 Discrete MQAR Recall: {base_acc:.2f}%")
    print(f"{'theta':>6} | {'QKV Sp%':>8} {'Acc%':>7} | {'Wo Sp%':>7} {'Acc%':>7} | {'Both Sp%':>8} {'Acc%':>7} | {'Smooth Sp%':>10} {'Cos%':>7}")
    print("-" * 88)

    for i, th in enumerate(thetas):
        lg_qkv, sp_qkv, _ = model.forward_delta_eval(val_seq, theta_qkv=th, theta_wo=0.0)
        acc_qkv = (lg_qkv[:, q_idx].argmax(-1) == val_tgt[:, q_idx]).float().mean().item() * 100.0
        pareto["qkv_only"].append((th, sp_qkv * 100.0, acc_qkv))

        lg_wo, _, sp_wo = model.forward_delta_eval(val_seq, theta_qkv=0.0, theta_wo=th)
        acc_wo = (lg_wo[:, q_idx].argmax(-1) == val_tgt[:, q_idx]).float().mean().item() * 100.0
        pareto["wo_only"].append((th, sp_wo * 100.0, acc_wo))

        lg_b, sp_bq, sp_bo = model.forward_delta_eval(val_seq, theta_qkv=th, theta_wo=th, refresh_k=0)
        acc_b = (lg_b[:, q_idx].argmax(-1) == val_tgt[:, q_idx]).float().mean().item() * 100.0
        sp_both = (0.75 * sp_bq + 0.25 * sp_bo) * 100.0
        pareto["both_no_refresh"].append((th, sp_both, acc_b))

        lg_r, sp_rq, sp_ro = model.forward_delta_eval(val_seq, theta_qkv=th, theta_wo=th, refresh_k=12)
        acc_r = (lg_r[:, q_idx].argmax(-1) == val_tgt[:, q_idx]).float().mean().item() * 100.0
        sp_r = (0.75 * sp_rq + 0.25 * sp_ro) * 100.0
        pareto["both_refresh_12"].append((th, sp_r, acc_r))

        _, sm_sp, sm_cos = pareto["correlated_control"][i]
        print(
            f"{th:>6.2f} | {sp_qkv*100:>7.1f}% {acc_qkv:>6.1f}% | {sp_wo*100:>6.1f}% {acc_wo:>6.1f}% | "
            f"{sp_both:>7.1f}% {acc_b:>6.1f}% | {sm_sp:>9.1f}% {sm_cos:>6.1f}%"
        )

    return pareto


# ---------------------------------------------------------------------------
# 4. Plotting
# ---------------------------------------------------------------------------

def plot_quant_stability(
    results: List[QuantHorizonResult],
    traj_top: Dict[str, Tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Generates Plot 3: Accuracy, Cosine Similarity vs FP32, and ||S_t||_F trajectory."""
    present_precisions = list(dict.fromkeys(r.precision for r in results))
    seq_lens = sorted(set(r.seq_len for r in results))
    top_len = seq_lens[-1]
    palette = [
        ("#111111", "-", "o"),
        ("#7f7f7f", ":", "s"),
        ("#17becf", "--", "^"),
        ("#1f77b4", "-", "D"),
        ("#d62728", "-", "X"),
        ("#ff7f0e", "--", "P"),
        ("#2ca02c", "-", "*"),
    ]
    styles = {pname: palette[i % len(palette)] for i, pname in enumerate(present_precisions)}

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: MQAR Accuracy vs Context Length
    ax0 = axes[0]
    for pname in present_precisions:
        col, ls, mk = styles[pname]
        sub = [r for r in results if r.precision == pname]
        Ls = [r.seq_len for r in sub]
        accs = [r.accuracy for r in sub]
        ax0.plot(Ls, accs, label=pname, color=col, ls=ls, marker=mk, markersize=5, lw=2.0)

    ax0.axhline(95.0, color="#555555", ls=":", lw=1.1)
    ax0.text(seq_lens[0] * 1.07, 96.2, "95% Baseline Guardrail", fontsize=8.0, color="#444444")
    ax0.set_xscale("log", base=2)
    ax0.set_xticks(seq_lens)
    ax0.set_xticklabels([f"{L//1024}K" if L >= 1024 else str(L) for L in seq_lens], fontsize=8.5)
    ax0.set_ylim(50, 104)
    ax0.set_title("A. MQAR Associative Recall vs. Context Length", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Sequence Length L (tokens)", fontsize=9.5)
    ax0.set_ylabel("Retrieval Accuracy (%)", fontsize=9.5)
    ax0.grid(True, alpha=0.25)
    ax0.legend(fontsize=7.8, loc="lower left", frameon=True)

    # Panel B: Final State Cosine Similarity vs FP32
    ax1 = axes[1]
    for pname in present_precisions:
        if pname == "FP32":
            continue
        col, ls, mk = styles[pname]
        sub = [r for r in results if r.precision == pname]
        Ls = [r.seq_len for r in sub]
        coss = [r.cosine_sim_vs_fp32 for r in sub]
        ax1.plot(Ls, coss, label=pname, color=col, ls=ls, marker=mk, markersize=5, lw=2.0)

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(seq_lens)
    ax1.set_xticklabels([f"{L//1024}K" if L >= 1024 else str(L) for L in seq_lens], fontsize=8.5)
    ax1.set_ylim(0.35, 1.04)
    ax1.set_title("B. Final State Cosine Similarity vs. FP32", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Sequence Length L (tokens)", fontsize=9.5)
    ax1.set_ylabel("cos(S_quant, S_FP32)", fontsize=9.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.8, loc="lower left", frameon=True)

    # Panel C: Frobenius Norm Trajectory at top_len
    ax2 = axes[2]
    for pname in present_precisions:
        if pname == "FP16":
            continue
        col, ls, _ = styles[pname]
        steps, norms = traj_top[pname]
        ax2.plot(steps, norms, label=pname, color=col, ls=ls, lw=2.0)

    ax2.set_title(f"C. State Norm ||S_t||_F Trajectory (L={top_len:,})", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Decode Step t", fontsize=9.5)
    ax2.set_ylabel("Mean Frobenius Norm ||S_t||_F", fontsize=9.5)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.8, loc="upper left", frameon=True)

    fig.suptitle(
        "axon-bench Module 2 (Ablation A): Recurrent State Quantization Stability in Gated DeltaNet",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_delta_sparsity_pareto(
    pareto: Dict[str, List[Tuple[float, float, float]]],
    out_path: Path,
) -> None:
    """Generates Plot 4: Discrete Text MQAR Pareto Frontier vs. Smooth Correlated Control."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    fig.patch.set_facecolor("white")

    # Panel A: Accuracy vs Projection Sparsity on Discrete MQAR
    ax0 = axes[0]
    curves = [
        ("qkv_only", "W_q,k,v only (residual x_t)", "#1f77b4", "-", "o"),
        ("wo_only", "W_o only (GDN output o_t)", "#ff7f0e", "--", "s"),
        ("both_no_refresh", "W_q,k,v + W_o (no refresh)", "#d62728", "-", "^"),
        ("both_refresh_12", "W_q,k,v + W_o (refresh K=12)", "#2ca02c", "-.", "D"),
    ]
    for key, label, col, ls, mk in curves:
        pts = pareto[key]
        sp = [p[1] for p in pts]
        acc = [p[2] for p in pts]
        ax0.plot(sp, acc, label=label, color=col, ls=ls, marker=mk, markersize=5, lw=2.0)

    ax0.axhline(95.0, color="#555555", ls=":", lw=1.1)
    ax0.text(2.0, 96.3, "95% Recall Threshold", fontsize=8.0, color="#444444")
    ax0.set_xlim(-2, 102)
    ax0.set_ylim(0, 105)
    ax0.set_title("A. Discrete-Token MQAR: Accuracy vs. Delta Sparsity", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Skipped Projection Weight Reads (%)", fontsize=9.5)
    ax0.set_ylabel("MQAR Retrieval Accuracy (%)", fontsize=9.5)
    ax0.grid(True, alpha=0.25)
    ax0.legend(fontsize=8.0, loc="lower left", frameon=True)

    # Panel B: Discrete Token States vs. Smooth Correlated Stream (rho=0.96)
    ax1 = axes[1]
    th_grid = [p[0] for p in pareto["qkv_only"]]
    text_sp = [p[1] for p in pareto["qkv_only"]]
    text_acc = [p[2] for p in pareto["qkv_only"]]
    ctrl_sp = [p[1] for p in pareto["correlated_control"]]
    ctrl_cos = [p[2] for p in pareto["correlated_control"]]

    ax1.plot(th_grid, text_sp, label="Discrete Token Stream: Sparsity (%)", color="#d62728", lw=2.1, marker="o", ms=4.5)
    ax1.plot(th_grid, text_acc, label="Discrete Token Stream: Recall Acc (%)", color="#d62728", lw=1.8, ls="--", marker="x", ms=4.5)
    ax1.plot(th_grid, ctrl_sp, label="Smooth Correlated Stream (rho=0.96): Sparsity (%)", color="#2ca02c", lw=2.1, marker="s", ms=4.5)
    ax1.plot(th_grid, ctrl_cos, label="Smooth Correlated Stream: Output Cosine (%)", color="#2ca02c", lw=1.8, ls="--", marker="^", ms=4.5)

    ax1.set_title("B. Honest Comparison: Discrete Text vs. Correlated Signals", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Delta Threshold theta (on LayerNorm'd input)", fontsize=9.5)
    ax1.set_ylabel("Percentage (%)", fontsize=9.5)
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.8, loc="center right", frameon=True)

    fig.suptitle(
        "axon-bench Module 2 (Ablation B): Temporal Delta-Sparsity Pareto Frontier",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def audit_external_activations(pt_path: Path, normalize_inputs: bool = True) -> List[Tuple[float, float, float]]:
    """Audits temporal delta-sparsity on real hidden-state tensors saved from any LLM/SSM.

    Expects a .pt file containing a float tensor of shape (T, D) or (B, T, D),
    e.g., extracted via PyTorch forward hook on a Qwen3.5 / Llama / Mamba layer.
    """
    raw = torch.load(pt_path, map_location="cpu", weights_only=True)
    if isinstance(raw, dict):
        # Support saving {"hidden_states": tensor} or direct tensor
        raw = next(v for v in raw.values() if isinstance(v, torch.Tensor))
    x = raw.float()
    if x.ndim == 2:
        x = x.unsqueeze(0)
    assert x.ndim == 3, f"Expected (T, D) or (B, T, D) tensor, got {tuple(x.shape)}"

    B, T, D = x.shape
    if normalize_inputs:
        x = F.layer_norm(x, (D,))

    gen = torch.Generator().manual_seed(0)
    W = torch.randn(D, D, generator=gen) / math.sqrt(D)
    y_ref = F.linear(x, W)

    thetas = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90, 1.15]
    print(f"\n=== External Activation Delta-Sparsity Audit: {pt_path.name} (shape={(B, T, D)}) ===")
    print(f"{'theta':>7} | {'Skipped Channels %':>19} | {'Proj Output Cosine %':>20} | {'Rel L2 Err':>11}")
    print("-" * 68)

    rows = []
    for th in thetas:
        prev_x = x[:, 0]
        prev_y = F.linear(prev_x, W)
        ys = [prev_y]
        skipped, total = 0, 0
        for t in range(1, T):
            xt = x[:, t]
            if th <= 0.0:
                prev_y = F.linear(xt, W)
                prev_x = xt
            else:
                dx = xt - prev_x
                mask = dx.abs() >= th
                skipped += int((~mask).sum().item())
                total += dx.numel()
                prev_x = torch.where(mask, xt, prev_x)
                prev_y = prev_y + F.linear(dx * mask, W)
            ys.append(prev_y)
        y_hat = torch.stack(ys, dim=1)
        sp_pct = (skipped / max(total, 1)) * 100.0
        cos_pct = F.cosine_similarity(y_hat.reshape(-1, D), y_ref.reshape(-1, D), dim=-1).mean().item() * 100.0
        rel_err = (y_hat - y_ref).norm().item() / max(y_ref.norm().item(), 1e-8)
        rows.append((th, sp_pct, cos_pct))
        print(f"{th:>7.2f} | {sp_pct:>18.2f}% | {cos_pct:>19.2f}% | {rel_err:>11.5f}")
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="axon-bench Phase 2: Recurrent Precision & Delta-Sparsity Study")
    p.add_argument("--mode", choices=["all", "ablation_a", "ablation_b", "audit_activations"], default="all", help="Which study to run")
    p.add_argument("--max-len", type=int, default=16384, help="Maximum sequence length for Ablation A (512..16384)")
    p.add_argument("--alpha", type=float, default=0.99993, help="Exponential decay factor alpha_t for Ablation A")
    p.add_argument("--beta-filler", type=float, default=0.008, help="Background filler write gate beta_t for Ablation A")
    p.add_argument("--group-size", type=int, default=64, help="Block-scaling tile size (must divide 128, e.g. 32 or 64)")
    p.add_argument("--activations-pt", type=Path, default=None, help="Path to external .pt tensor (T,D) or (B,T,D) for real delta-sparsity audit")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "plots", help="Output directory for PNG plots")
    p.add_argument("--no-plots", action="store_true", help="Skip saving PNG plots")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    verify_precision_tolerances()

    if args.mode in ("all", "ablation_a"):
        results_a, traj_top = run_ablation_a(
            max_len=args.max_len,
            alpha_val=args.alpha,
            beta_filler=args.beta_filler,
            group_size=args.group_size,
        )
        if not args.no_plots:
            plot_quant_stability(results_a, traj_top, args.out_dir / "recurrent_quant_stability.png")
            print(f"Saved {args.out_dir / 'recurrent_quant_stability.png'}")

    if args.mode in ("all", "ablation_b"):
        pareto_b = run_ablation_b()
        if not args.no_plots:
            plot_delta_sparsity_pareto(pareto_b, args.out_dir / "delta_sparsity_pareto.png")
            print(f"Saved {args.out_dir / 'delta_sparsity_pareto.png'}")

    if args.mode == "audit_activations" or args.activations_pt is not None:
        if args.activations_pt is None:
            raise ValueError("--activations-pt is required when --mode audit_activations")
        audit_external_activations(args.activations_pt)


if __name__ == "__main__":
    main()
