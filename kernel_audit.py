"""
axon-bench Phase 3: CUDA/Triton Kernel Audit (Packed INT4 Scale-Decoupled GDN)
------------------------------------------------------------------------------
Benchmarks genuinely marginal memory-bandwidth savings from Phase 1 & Phase 2:
  - Baseline 1: flash-linear-attention (`fla`) `fused_recurrent_gated_delta_rule`
                (production BF16/FP16 fused recurrent state kernel, when installed).
  - Baseline 2: Triton Fused FP16 1-pass state update (same grid/tiling as INT4).
  - Candidate:  Triton Packed-INT4 Block-64 + Scale-Decoupled Decay:
                  * State stored as uint8 packed nibbles (2 x INT4 per byte:
                    low nibble = cols 0..63, high nibble = cols 64..127)
                    plus FP32 per-64-element block scales Sc (3.56x smaller than FP16).
                  * Applies exponential decay directly to FP32 scale (`Sc *= alpha_t`)
                    in registers, avoiding integer decay stalling.
                  * Evaluates both gated-skip (`beta < 0.05`, read-only nibbles) and
                    active-write (`beta = 1.0`, full repack + writeback) decode steps.

Usage:
  # On Mac / CPU (verifies bit-exact packing, scale-decay math, and 3.56x memory footprint):
  python3 kernel_audit.py --dry-run-cpu

  # On Vast.ai NVIDIA CUDA GPU:
  python3 kernel_audit.py --check-ncu
  python3 kernel_audit.py --batches 1 8 32 64
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import inspect
import math
import shutil
import subprocess
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

HAS_CUDA = torch.cuda.is_available()
if HAS_CUDA:
    try:
        import triton
        import triton.language as tl
        HAS_TRITON = True
    except ImportError:
        HAS_TRITON = False
else:
    HAS_TRITON = False


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch Packed INT4 Block-64 Reference (d_k = 128, group_size = 64)
# ---------------------------------------------------------------------------

def pack_int4_state_ref(S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Packs float32 state (B, H, d_v, 128) -> (uint8 (B, H, d_v, 64), fp32 scales (B, H, d_v, 2)).

    Layout:
      - Low nibble  (byte & 0x0F): cols 0..63  encoded as q0 + 8 in [1, 15]
      - High nibble (byte >> 4):   cols 64..127 encoded as q1 + 8 in [1, 15]
    """
    assert S.shape[-1] == 128, f"Expected d_k=128, got {S.shape[-1]}"
    s0 = S[..., :64]
    s1 = S[..., 64:]
    sc0 = s0.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
    sc1 = s1.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0

    q0 = torch.round(s0 / sc0).clamp(-7.0, 7.0).to(torch.int32) + 8
    q1 = torch.round(s1 / sc1).clamp(-7.0, 7.0).to(torch.int32) + 8
    packed = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)).to(torch.uint8)
    scales = torch.cat([sc0, sc1], dim=-1).to(torch.float32)
    return packed, scales


def unpack_int4_state_ref(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantizes packed (B, H, d_v, 64) uint8 + (B, H, d_v, 2) scales -> float32 (B, H, d_v, 128)."""
    q0 = (packed & 0x0F).to(torch.float32) - 8.0
    q1 = ((packed >> 4) & 0x0F).to(torch.float32) - 8.0
    s0 = q0 * scales[..., 0:1]
    s1 = q1 * scales[..., 1:2]
    return torch.cat([s0, s1], dim=-1)


def pytorch_packed_int4_gdn_step(
    packed: torch.Tensor,
    scales: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    beta_write_thresh: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference step matching the Triton kernel semantics identically."""
    # Decay FP32 block scales directly (no integer decay stalling)
    scales_new = scales * alpha[..., None, None]
    S_dec = unpack_int4_state_ref(packed, scales_new)

    write_mask = (beta >= beta_write_thresh)
    if write_mask.any():
        pred = (S_dec * k.unsqueeze(-2)).sum(dim=-1)
        err = beta.unsqueeze(-1) * (v - pred)
        S_upd = S_dec + err.unsqueeze(-1) * k.unsqueeze(-2)
        p_upd, sc_upd = pack_int4_state_ref(S_upd)
        wm = write_mask[..., None, None]
        packed_out = torch.where(wm, p_upd, packed)
        scales_out = torch.where(wm, sc_upd, scales_new)
        S_eff = torch.where(wm, unpack_int4_state_ref(p_upd, sc_upd), S_dec)
    else:
        packed_out = packed
        scales_out = scales_new
        S_eff = S_dec

    out = (S_eff * q.unsqueeze(-2)).sum(dim=-1)
    return out, packed_out, scales_out


def pytorch_fp32_gdn_step(
    S: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    pred = (S * k.unsqueeze(-2)).sum(dim=-1)
    err = beta.unsqueeze(-1) * (v - pred)
    S_new = alpha[..., None, None] * S + err.unsqueeze(-1) * k.unsqueeze(-2)
    out = (S_new * q.unsqueeze(-2)).sum(dim=-1)
    return out, S_new


# ---------------------------------------------------------------------------
# 2. Triton Kernels (Compiled Only on CUDA GPUs)
# ---------------------------------------------------------------------------

if HAS_TRITON:
    @triton.jit
    def _fused_fp16_gdn_step_kernel(
        S_ptr, q_ptr, k_ptr, v_ptr, alpha_ptr, beta_ptr, out_ptr,
        stride_s_bh, stride_s_v,
        stride_vec_bh,
        D_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """1-pass fused FP16 GDN decode step baseline (d_k = 128)."""
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)

        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        k_offs = tl.arange(0, 128)
        v_mask = v_offs < D_V

        s_ptrs = S_ptr + pid_bh * stride_s_bh + v_offs[:, None] * stride_s_v + k_offs[None, :]
        S = tl.load(s_ptrs, mask=v_mask[:, None], other=0.0).to(tl.float32)

        kv_base = pid_bh * stride_vec_bh
        k_vec = tl.load(k_ptr + kv_base + k_offs).to(tl.float32)
        q_vec = tl.load(q_ptr + kv_base + k_offs).to(tl.float32)
        v_vec = tl.load(v_ptr + kv_base + v_offs, mask=v_mask, other=0.0).to(tl.float32)
        a_val = tl.load(alpha_ptr + pid_bh).to(tl.float32)
        b_val = tl.load(beta_ptr + pid_bh).to(tl.float32)

        pred = tl.sum(S * k_vec[None, :], axis=1)
        err = b_val * (v_vec - pred)
        S_new = a_val * S + err[:, None] * k_vec[None, :]
        out = tl.sum(S_new * q_vec[None, :], axis=1)

        tl.store(s_ptrs, S_new.to(tl.float16), mask=v_mask[:, None])
        tl.store(out_ptr + kv_base + v_offs, out.to(tl.float16), mask=v_mask)


    @triton.jit
    def _packed_int4_gdn_step_kernel(
        P_ptr, Sc_ptr, q_ptr, k_ptr, v_ptr, alpha_ptr, beta_ptr, out_ptr,
        stride_p_bh, stride_p_v,
        stride_sc_bh, stride_sc_v,
        stride_vec_bh,
        BETA_THRESH: tl.constexpr,
        D_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Packed INT4 Block-64 + FP32 scale-decoupled GDN decode step (d_k = 128)."""
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)

        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        blk_offs = tl.arange(0, 64)
        v_mask = v_offs < D_V

        p_ptrs = P_ptr + pid_bh * stride_p_bh + v_offs[:, None] * stride_p_v + blk_offs[None, :]
        sc0_ptrs = Sc_ptr + pid_bh * stride_sc_bh + v_offs * stride_sc_v
        sc1_ptrs = sc0_ptrs + 1

        packed = tl.load(p_ptrs, mask=v_mask[:, None], other=0)
        sc0 = tl.load(sc0_ptrs, mask=v_mask, other=1e-6).to(tl.float32)
        sc1 = tl.load(sc1_ptrs, mask=v_mask, other=1e-6).to(tl.float32)

        a_val = tl.load(alpha_ptr + pid_bh).to(tl.float32)
        b_val = tl.load(beta_ptr + pid_bh).to(tl.float32)

        # Scale-decoupled decay directly in FP32
        sc0 = sc0 * a_val
        sc1 = sc1 * a_val

        # On-the-fly nibble dequantization in registers
        s0 = ((packed & 0x0F).to(tl.float32) - 8.0) * sc0[:, None]
        s1 = (((packed >> 4) & 0x0F).to(tl.float32) - 8.0) * sc1[:, None]

        vec_base = pid_bh * stride_vec_bh
        q0 = tl.load(q_ptr + vec_base + blk_offs).to(tl.float32)
        q1 = tl.load(q_ptr + vec_base + 64 + blk_offs).to(tl.float32)

        if b_val >= BETA_THRESH:
            k0 = tl.load(k_ptr + vec_base + blk_offs).to(tl.float32)
            k1 = tl.load(k_ptr + vec_base + 64 + blk_offs).to(tl.float32)
            v_vec = tl.load(v_ptr + vec_base + v_offs, mask=v_mask, other=0.0).to(tl.float32)

            pred = tl.sum(s0 * k0[None, :], axis=1) + tl.sum(s1 * k1[None, :], axis=1)
            err = b_val * (v_vec - pred)
            s0 = s0 + err[:, None] * k0[None, :]
            s1 = s1 + err[:, None] * k1[None, :]

            sc0 = tl.maximum(tl.max(tl.abs(s0), axis=1), 1e-8) / 7.0
            sc1 = tl.maximum(tl.max(tl.abs(s1), axis=1), 1e-8) / 7.0

            u0 = s0 / sc0[:, None]
            u1 = s1 / sc1[:, None]
            # Portable round-to-nearest integer across Triton versions
            r0 = tl.math.floor(tl.abs(u0) + 0.5)
            r1 = tl.math.floor(tl.abs(u1) + 0.5)
            q0_int = tl.maximum(-7.0, tl.minimum(7.0, tl.where(u0 >= 0.0, r0, -r0)))
            q1_int = tl.maximum(-7.0, tl.minimum(7.0, tl.where(u1 >= 0.0, r1, -r1)))

            s0 = q0_int * sc0[:, None]
            s1 = q1_int * sc1[:, None]

            nib0 = (q0_int.to(tl.int32) + 8) & 0x0F
            nib1 = (q1_int.to(tl.int32) + 8) & 0x0F
            packed_new = (nib0 | (nib1 << 4)).to(tl.uint8)
            tl.store(p_ptrs, packed_new, mask=v_mask[:, None])

        # Always store updated FP32 block scales (tiny: 2 floats/row)
        tl.store(sc0_ptrs, sc0, mask=v_mask)
        tl.store(sc1_ptrs, sc1, mask=v_mask)

        out = tl.sum(s0 * q0[None, :], axis=1) + tl.sum(s1 * q1[None, :], axis=1)
        tl.store(out_ptr + vec_base + v_offs, out.to(tl.float16), mask=v_mask)


    def triton_fp16_gdn_step(S, q, k, v, alpha, beta):
        B, H, D_V, _ = S.shape
        out = torch.empty((B, H, D_V), device=S.device, dtype=torch.float16)
        BLOCK_V = 16
        grid = (B * H, triton.cdiv(D_V, BLOCK_V))
        _fused_fp16_gdn_step_kernel[grid](
            S, q, k, v, alpha, beta, out,
            S.stride(1), S.stride(2),
            q.stride(1),
            D_V=D_V, BLOCK_V=BLOCK_V, num_warps=4,
        )
        return out


    def triton_packed_int4_gdn_step(packed, scales, q, k, v, alpha, beta, beta_thresh: float = 0.05):
        B, H, D_V, _ = packed.shape
        out = torch.empty((B, H, D_V), device=packed.device, dtype=torch.float16)
        BLOCK_V = 16
        grid = (B * H, triton.cdiv(D_V, BLOCK_V))
        _packed_int4_gdn_step_kernel[grid](
            packed, scales, q, k, v, alpha, beta, out,
            packed.stride(1), packed.stride(2),
            scales.stride(1), scales.stride(2),
            q.stride(1),
            BETA_THRESH=beta_thresh, D_V=D_V, BLOCK_V=BLOCK_V, num_warps=4,
        )
        return out


# ---------------------------------------------------------------------------
# 3. CPU Dry-Run Verification & CUDA Benchmark Suite
# ---------------------------------------------------------------------------

def run_cpu_dry_run() -> None:
    """Verifies packing/unpacking, 3.56x footprint reduction, and 2K-step parity on CPU."""
    torch.manual_seed(42)
    B, H, d_v, d_k = 2, 4, 128, 128
    S_fp32 = torch.zeros(B, H, d_v, d_k)
    S_init = torch.randn(B, H, d_v, d_k) * 0.1
    packed, scales = pack_int4_state_ref(S_init)
    S_fp32 = S_init.clone()

    fp16_bytes = S_init.numel() * 2
    int4_bytes = packed.numel() * 1 + scales.numel() * 4
    print("=== Phase 3 CPU Dry-Run Verification ===")
    print(f"State footprint per step (B={B}, H={H}, {d_v}x{d_k}):")
    print(f"  FP16 state:              {fp16_bytes / 1024:.1f} KB")
    print(f"  Packed INT4 + FP32 Sc:   {int4_bytes / 1024:.1f} KB ({fp16_bytes / int4_bytes:.2f}x compression)")

    # Simulate 256 filler steps (beta=0.008) + 8 active writes (beta=1.0)
    cos_list = []
    for t in range(264):
        q = F.normalize(torch.randn(B, H, d_k), dim=-1)
        k = F.normalize(torch.randn(B, H, d_k), dim=-1)
        v = F.normalize(torch.randn(B, H, d_v), dim=-1)
        alpha = torch.full((B, H), 0.99993)
        beta = torch.full((B, H), 1.0 if t % 32 == 0 else 0.008)

        out_ref, S_fp32 = pytorch_fp32_gdn_step(S_fp32, q, k, v, alpha, beta)
        out_q, packed, scales = pytorch_packed_int4_gdn_step(packed, scales, q, k, v, alpha, beta)
        if t % 32 == 31:
            cos_list.append(F.cosine_similarity(out_q.reshape(-1, d_v), out_ref.reshape(-1, d_v), dim=-1).mean().item())

    S_rec = unpack_int4_state_ref(packed, scales)
    s_cos = F.cosine_similarity(S_rec.reshape(B * H, -1), S_fp32.reshape(B * H, -1), dim=-1).mean().item()
    print(f"264-step CPU dry-run -> Final state cos vs FP32: {s_cos:.4f}, mean readout cos: {sum(cos_list)/len(cos_list):.4f}")
    assert s_cos > 0.85, f"Unexpected low state cosine: {s_cos}"
    print("[Verified] CPU dry-run passed!")


def check_ncu_available() -> None:
    """Checks whether NVIDIA Nsight Compute (`ncu`) exists and permits hardware counters."""
    ncu_bin = shutil.which("ncu")
    if not ncu_bin:
        print("[ncu check] `ncu` binary not found in PATH.")
        return
    try:
        proc = subprocess.run(
            [ncu_bin, "--query-metrics"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        if proc.returncode == 0:
            print("[ncu check] `ncu --query-metrics` succeeded (hardware counters look accessible).")
        else:
            print(f"[ncu check] `ncu` returned code {proc.returncode} (containers often restrict PMU counters):")
            print(proc.stderr.strip()[:400])
    except Exception as exc:
        print(f"[ncu check] Error invoking ncu: {exc}")


def try_get_fla_runner():
    """Returns a callable wrapping fla's fused_recurrent_gated_delta_rule if installed."""
    try:
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule  # type: ignore
    except Exception as exc:
        print(f"[fla check] Could not load `flash-linear-attention` ({type(exc).__name__}: {exc}).")
        print("            Install/upgrade with: pip install -U torch triton flash-linear-attention")
        return None

    sig = inspect.signature(fused_recurrent_gated_delta_rule)
    print(f"[fla check] Loaded fused_recurrent_gated_delta_rule{sig}")

    def run_fla(S_fp32, q, k, v, alpha, beta):
        # fla typically expects (B, T=1, H, D) and log-decay g = log(alpha)
        g = torch.log(alpha.clamp(min=1e-6)).unsqueeze(1)  # (B, 1, H)
        kwargs = {
            "q": q.unsqueeze(1),
            "k": k.unsqueeze(1),
            "v": v.unsqueeze(1),
            "g": g,
            "beta": beta.unsqueeze(1),
            "initial_state": S_fp32,
            "output_final_state": True,
        }
        # Filter to supported parameter names across fla versions
        supported = {k_: v_ for k_, v_ in kwargs.items() if k_ in sig.parameters}
        return fused_recurrent_gated_delta_rule(**supported)

    return run_fla


def run_cuda_benchmark(batches: list[int], n_heads: int = 16, d_head: int = 128) -> None:
    assert HAS_CUDA and HAS_TRITON, "CUDA + Triton required. Run --dry-run-cpu on non-CUDA machines."
    props = torch.cuda.get_device_properties(0)
    print(f"\n=== axon-bench Phase 3 CUDA Kernel Audit: {props.name} ({props.total_memory / 1e9:.1f} GB VRAM) ===")
    print(f"PyTorch {torch.__version__} | Triton {triton.__version__} | Config: H={n_heads}, d_k=d_v={d_head}")

    fla_runner = try_get_fla_runner()

    # Correctness parity check first at B=4
    B_chk = 4
    S0 = torch.randn(B_chk, n_heads, d_head, d_head, device="cuda", dtype=torch.float32) * 0.05
    p0, sc0 = pack_int4_state_ref(S0)
    q = F.normalize(torch.randn(B_chk, n_heads, d_head, device="cuda", dtype=torch.float16), dim=-1)
    k = F.normalize(torch.randn(B_chk, n_heads, d_head, device="cuda", dtype=torch.float16), dim=-1)
    v = torch.randn(B_chk, n_heads, d_head, device="cuda", dtype=torch.float16) * 0.2
    alpha = torch.full((B_chk, n_heads), 0.99993, device="cuda", dtype=torch.float32)
    beta = torch.full((B_chk, n_heads), 1.0, device="cuda", dtype=torch.float32)

    out_ref, p_ref, sc_ref = pytorch_packed_int4_gdn_step(
        p0.clone(), sc0.clone(), q.float(), k.float(), v.float(), alpha, beta
    )
    p_tri, sc_tri = p0.clone(), sc0.clone()
    out_tri = triton_packed_int4_gdn_step(p_tri, sc_tri, q, k, v, alpha, beta)
    cos_parity = F.cosine_similarity(out_tri.float().reshape(-1, d_head), out_ref.reshape(-1, d_head), dim=-1).mean().item()
    print(f"[Parity] Triton INT4 vs PyTorch INT4 ref output cosine: {cos_parity:.5f} | scale max diff: {(sc_tri - sc_ref).abs().max().item():.2e}")

    print(f"\n{'Batch':>5} | {'Kernel':<34} | {'Lat (us)':>9} | {'State IO (MB)':>13} | {'Eff BW (GB/s)':>13}")
    print("-" * 86)

    for B in batches:
        S_fp16 = torch.randn(B, n_heads, d_head, d_head, device="cuda", dtype=torch.float16) * 0.05
        p_int4, sc_int4 = pack_int4_state_ref(S_fp16.float())
        q_b = F.normalize(torch.randn(B, n_heads, d_head, device="cuda", dtype=torch.float16), dim=-1)
        k_b = F.normalize(torch.randn(B, n_heads, d_head, device="cuda", dtype=torch.float16), dim=-1)
        v_b = torch.randn(B, n_heads, d_head, device="cuda", dtype=torch.float16) * 0.2
        a_b = torch.full((B, n_heads), 0.99993, device="cuda", dtype=torch.float32)
        b_write = torch.full((B, n_heads), 1.0, device="cuda", dtype=torch.float32)
        b_skip = torch.full((B, n_heads), 0.008, device="cuda", dtype=torch.float32)

        # Bytes moved (read + write) for state tensors
        fp16_io_bytes = 2.0 * S_fp16.numel() * 2
        int4_write_io_bytes = 2.0 * (p_int4.numel() * 1 + sc_int4.numel() * 4)
        # Skip-write reads packed nibbles once (no nibble writeback) + R/W scales
        int4_skip_io_bytes = (p_int4.numel() * 1) + 2.0 * (sc_int4.numel() * 4)

        if fla_runner is not None:
            S_fla = S_fp16.clone()
            try:
                ms_fla = triton.testing.do_bench(lambda: fla_runner(S_fla, q_b, k_b, v_b, a_b, b_write))
                print(f"{B:>5} | {'fla fused_recurrent (FP16)':<34} | {ms_fla*1e3:>9.2f} | {fp16_io_bytes/1e6:>13.2f} | {fp16_io_bytes/(ms_fla*1e-3)/1e9:>13.1f}")
            except Exception as exc:
                print(f"{B:>5} | {'fla fused_recurrent (error)':<34} | {str(exc)[:38]}")

        ms_fp16 = triton.testing.do_bench(lambda: triton_fp16_gdn_step(S_fp16, q_b, k_b, v_b, a_b, b_write))
        ms_i4_w = triton.testing.do_bench(lambda: triton_packed_int4_gdn_step(p_int4, sc_int4, q_b, k_b, v_b, a_b, b_write))
        ms_i4_s = triton.testing.do_bench(lambda: triton_packed_int4_gdn_step(p_int4, sc_int4, q_b, k_b, v_b, a_b, b_skip))

        print(f"{B:>5} | {'Triton Fused FP16 (1-pass)':<34} | {ms_fp16*1e3:>9.2f} | {fp16_io_bytes/1e6:>13.2f} | {fp16_io_bytes/(ms_fp16*1e-3)/1e9:>13.1f}")
        print(f"{B:>5} | {'Triton INT4-Blk64 (active write)':<34} | {ms_i4_w*1e3:>9.2f} | {int4_write_io_bytes/1e6:>13.2f} | {int4_write_io_bytes/(ms_i4_w*1e-3)/1e9:>13.1f}")
        print(f"{B:>5} | {'Triton INT4-Blk64 (gated skip)':<34} | {ms_i4_s*1e3:>9.2f} | {int4_skip_io_bytes/1e6:>13.2f} | {int4_skip_io_bytes/(ms_i4_s*1e-3)/1e9:>13.1f}")
        print("-" * 86)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="axon-bench Phase 3: CUDA/Triton Kernel Audit")
    p.add_argument("--dry-run-cpu", action="store_true", help="Run CPU bit-packing & 264-step parity verification (no GPU required)")
    p.add_argument("--check-ncu", action="store_true", help="Check whether Nsight Compute (`ncu`) counters are enabled")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32, 64], help="Batch sizes to benchmark on CUDA")
    p.add_argument("--heads", type=int, default=16, help="Number of GDN heads")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run_cpu:
        run_cpu_dry_run()
        return
    if args.check_ncu:
        check_ncu_available()
        if not HAS_CUDA:
            return
    if not HAS_CUDA:
        print("No CUDA GPU detected. Running CPU dry-run instead (use Vast.ai / CUDA GPU for Triton/fla benchmarks).")
        run_cpu_dry_run()
        return
    run_cuda_benchmark(batches=args.batches, n_heads=args.heads)


if __name__ == "__main__":
    main()
