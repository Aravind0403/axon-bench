"""Automated sanity & invariant tests for axon-bench (Phase 1 & Phase 2)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from energy_roofline import (
    DeltaCodingConfig,
    ModelConfig,
    NODE_45NM_HOROWITZ,
    NODE_5NM_7NM,
    evaluate_variant,
    sram_energy_per_byte,
)
from delta_quant_stability import (
    MiniGDNLayer,
    audit_external_activations,
    generate_mqar_stream,
    quantize_bf16,
    quantize_fp16,
    quantize_fp32,
    quantize_fp8_e4m3_sw,
    quantize_int4_block,
    quantize_int4_block_parts,
    run_gdn_quant_trajectory,
)


def test_banked_sram_scaling_monotonic() -> None:
    """Larger SRAM capacities must incur strictly higher pJ/byte due to wire/NoC capacitance."""
    for node in (NODE_5NM_7NM, NODE_45NM_HOROWITZ):
        caps = [32 * 1024, 1024**2, 16 * 1024**2, 64 * 1024**2]
        energies = [sram_energy_per_byte(node, c)[0] for c in caps]
        assert energies == sorted(energies) and energies[0] < energies[-1]


def test_gqa_spill_cliff_boundary() -> None:
    """32L 8-KV-head FP16 GQA (128 KB/tok) fits in 64 MB at L=512 and spills at L=513+."""
    cfg = ModelConfig()
    sram_64mb = 64.0 * 1024 * 1024
    r_512 = evaluate_variant("gqa_fp16", 512, cfg, sram_64mb, NODE_5NM_7NM)
    r_1024 = evaluate_variant("gqa_fp16", 1024, cfg, sram_64mb, NODE_5NM_7NM)
    assert abs(r_512.state_footprint_bytes / (1024**2) - 64.0) < 1e-6
    assert r_512.spilled_to_dram is False
    assert r_1024.spilled_to_dram is True
    assert r_1024.state_energy_pj_nom > 8.0 * r_512.state_energy_pj_nom


def test_gdn_fixed_footprint_and_fusion_savings() -> None:
    """GDN footprint stays O(1) across L; 1-pass fusion beats 3-pass unfused state energy."""
    cfg = ModelConfig()
    sram_64mb = 64.0 * 1024 * 1024
    r_unfused = evaluate_variant("gdn_unfused_fp16", 16384, cfg, sram_64mb, NODE_5NM_7NM)
    r_fused = evaluate_variant("gdn_fused_fp16", 16384, cfg, sram_64mb, NODE_5NM_7NM)
    r_int4 = evaluate_variant("gdn_fused_int4", 16384, cfg, sram_64mb, NODE_5NM_7NM)

    assert not r_fused.spilled_to_dram and not r_int4.spilled_to_dram
    assert r_fused.state_energy_pj_nom < 0.5 * r_unfused.state_energy_pj_nom
    assert r_int4.state_energy_pj_nom < 0.25 * r_fused.state_energy_pj_nom


def test_delta_coding_accounts_for_buffer_overhead() -> None:
    """Delta-coding adds persistent (x_{t-1}, y_{t-1}) SRAM state footprint over plain GDN."""
    cfg = ModelConfig()
    sram_64mb = 64.0 * 1024 * 1024
    r_plain = evaluate_variant("gdn_fused_fp16", 4096, cfg, sram_64mb, NODE_5NM_7NM)
    r_delta = evaluate_variant(
        "gdn_delta_spike", 4096, cfg, sram_64mb, NODE_5NM_7NM, delta_cfg=DeltaCodingConfig()
    )
    assert r_delta.state_footprint_bytes > r_plain.state_footprint_bytes
    assert r_delta.delta_overhead_bytes_per_tok > 0.0


def test_quantizers_and_e4m3_parity() -> None:
    """Validates BF16/FP16 tolerances, E4M3fn parity, and INT4 nibble bounds [-7, 7]."""
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(4, 128, 128, generator=gen) * 2.0

    assert torch.allclose(quantize_bf16(x), x, rtol=1e-2, atol=1e-2)
    assert torch.allclose(quantize_fp16(x), x, rtol=2e-3, atol=2e-3)

    ref_fp8 = x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    sw_fp8 = quantize_fp8_e4m3_sw(x)
    assert (ref_fp8 == sw_fp8).float().mean().item() > 0.999

    nibbles, scales = quantize_int4_block_parts(x, group_size=64)
    assert nibbles.min().item() >= -7.0 and nibbles.max().item() <= 7.0
    assert (scales > 0.0).all()


def test_scale_decoupled_beats_step_requant_at_2k() -> None:
    """Scale-decoupled INT4 preserves higher cosine similarity than step-wise Block-64 at L=2048."""
    stream = generate_mqar_stream(batch_size=4, seq_len=2048, n_pairs=16, d_k=128, seed=7)
    acc_fp32, s_fp32, _, _ = run_gdn_quant_trajectory(stream, quantize_fp32, False)
    _, s_naive, _, _ = run_gdn_quant_trajectory(stream, lambda t: quantize_int4_block(t, 64), False)
    _, s_dec, _, _ = run_gdn_quant_trajectory(stream, quantize_fp32, True, group_size=64)

    assert acc_fp32 >= 95.0
    cos_naive = torch.nn.functional.cosine_similarity(s_naive.reshape(4, -1), s_fp32.reshape(4, -1)).mean().item()
    cos_dec = torch.nn.functional.cosine_similarity(s_dec.reshape(4, -1), s_fp32.reshape(4, -1)).mean().item()
    assert cos_dec > cos_naive


def test_delta_eval_exact_at_zero_threshold_and_external_audit() -> None:
    """When theta=0, delta-eval matches dense forward_train; external .pt audit works."""
    torch.manual_seed(0)
    layer = MiniGDNLayer(d_model=32, n_heads=4)
    x = torch.randn(2, 12, 32)
    out_dense = layer.forward_train(x)
    out_delta, st = layer.forward_delta_eval(x, theta_qkv=0.0, theta_wo=0.0)
    assert torch.allclose(out_dense, out_delta, atol=1e-5)
    assert st["qkv_sparsity"] == 0.0 and st["wo_sparsity"] == 0.0

    with tempfile.TemporaryDirectory() as tmp:
        pt_file = Path(tmp) / "acts.pt"
        torch.save(x, pt_file)
        rows = audit_external_activations(pt_file)
        assert rows[0][1] == 0.0 and rows[0][2] > 99.99


def test_packed_int4_kernel_reference_roundtrip() -> None:
    """Verifies uint8 nibble packing (cols 0..63 / 64..127) and scale-decoupled step."""
    from kernel_audit import pack_int4_state_ref, pytorch_packed_int4_gdn_step, unpack_int4_state_ref

    torch.manual_seed(3)
    S = torch.randn(2, 4, 128, 128) * 0.2
    packed, scales = pack_int4_state_ref(S)
    assert packed.dtype == torch.uint8 and packed.shape == (2, 4, 128, 64)
    assert scales.shape == (2, 4, 128, 2)
    S_rec = unpack_int4_state_ref(packed, scales)
    cos = torch.nn.functional.cosine_similarity(S_rec.reshape(8, -1), S.reshape(8, -1)).mean().item()
    assert cos > 0.96

    q = torch.nn.functional.normalize(torch.randn(2, 4, 128), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(2, 4, 128), dim=-1)
    v = torch.randn(2, 4, 128) * 0.2
    a = torch.full((2, 4), 0.99993)
    b = torch.full((2, 4), 0.008)
    out, _, scales_after = pytorch_packed_int4_gdn_step(packed, scales, q, k, v, a, b)
    assert out.shape == (2, 4, 128)
    assert torch.allclose(scales_after, scales * 0.99993)
