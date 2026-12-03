"""
axon-bench Phase 1: Banked-SRAM vs. DRAM Energy & Roofline Simulator
--------------------------------------------------------------------
Analytical hardware-architecture simulator quantifying:
  1. Banked on-chip SRAM capacity scaling (32 KB -> 64 MB) vs. off-chip DRAM/HBM
     under explicit CMOS process-node assumptions (45nm Horowitz baseline and
     7nm/5nm CACTI-scaled sensitivity bands).
  2. The "SRAM Spill Cliff" across L in [32, 16384] for GQA (FP16/FP8 KV),
     Fixed-State Gated DeltaNet (FP16 / Block-Scaled INT4), and 3:1 Hybrid models,
     separating dynamic state traffic from static weight streaming (B=1 vs B=16).
  3. Algebraic state-pass fusion (3-pass unfused vs. 1-pass fused GDN) and
     full-overhead accounting for temporal delta-coding on linear projections
     (including (x_{t-1}, y_{t-1}) SRAM buffers, separate W_o statistics, and
     periodic dense refresh K=64).
  4. Energy-Modified Roofline: eta(AI) = 1 / (eps_compute + eps_mem / AI) [FLOPs/pJ].

Outputs:
  - plots/sram_spill_cliff.png
  - plots/energy_roofline.png
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# 1. Hardware & CMOS Process-Node Parameters (Horowitz 2014 + CACTI Scaling)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProcessNodeSpec:
    """Energy constants (pJ) for compute and memory hierarchy at a CMOS node.

    All memory energies are expressed in pJ per byte transferred (nominal, min, max)
    to capture bank-muxing, bitline length, and NoC routing sensitivity.
    """

    name: str
    # Compute energy per FLOP (1 MAC = 2 FLOPs)
    fp16_pj_per_flop_nom: float
    fp16_pj_per_flop_range: Tuple[float, float]
    int4_pj_per_flop_nom: float
    int4_pj_per_flop_range: Tuple[float, float]

    # Banked on-chip SRAM energy (pJ / byte) parameterized by capacity:
    # Modeled as: e_bank_local + k_noc * sqrt(capacity_mb)
    # Calibrated to CACTI/Horowitz anchor points across 32 KB -> 64 MB.
    sram_32kb_pj_per_byte: Tuple[float, float, float]   # (nom, min, max)
    sram_1mb_pj_per_byte: Tuple[float, float, float]
    sram_16mb_pj_per_byte: Tuple[float, float, float]
    sram_64mb_pj_per_byte: Tuple[float, float, float]

    # Off-chip DRAM energy (pJ / byte) — I/O pad & package capacitance scales poorly
    hbm3e_pj_per_byte: Tuple[float, float, float]
    lpddr5_pj_per_byte: Tuple[float, float, float]


NODE_5NM_7NM = ProcessNodeSpec(
    name="5nm/7nm Advanced (CACTI-scaled)",
    # 5nm/7nm: ~0.25 pJ/FP16-MAC -> 0.125 pJ/FLOP; ~0.05 pJ/INT4-MAC -> 0.025 pJ/FLOP
    fp16_pj_per_flop_nom=0.125,
    fp16_pj_per_flop_range=(0.09, 0.18),
    int4_pj_per_flop_nom=0.025,
    int4_pj_per_flop_range=(0.015, 0.045),
    sram_32kb_pj_per_byte=(0.45, 0.30, 0.65),
    sram_1mb_pj_per_byte=(1.10, 0.80, 1.50),
    sram_16mb_pj_per_byte=(2.20, 1.50, 3.00),
    sram_64mb_pj_per_byte=(3.80, 2.80, 5.00),
    hbm3e_pj_per_byte=(40.0, 28.0, 56.0),     # ~3.5 - 7.0 pJ/bit
    lpddr5_pj_per_byte=(88.0, 64.0, 120.0),   # ~8.0 - 15.0 pJ/bit
)

NODE_45NM_HOROWITZ = ProcessNodeSpec(
    name="45nm Baseline (Horowitz ISSCC'14)",
    # 45nm: ~1.1 pJ/FP16-MAC -> 0.55 pJ/FLOP; ~0.15 pJ/INT4-MAC -> 0.075 pJ/FLOP
    fp16_pj_per_flop_nom=0.55,
    fp16_pj_per_flop_range=(0.45, 0.70),
    int4_pj_per_flop_nom=0.075,
    int4_pj_per_flop_range=(0.05, 0.12),
    sram_32kb_pj_per_byte=(2.50, 1.80, 3.20),
    sram_1mb_pj_per_byte=(9.00, 7.00, 12.0),
    sram_16mb_pj_per_byte=(21.0, 16.0, 27.0),
    sram_64mb_pj_per_byte=(37.0, 29.0, 46.0),
    hbm3e_pj_per_byte=(160.0, 128.0, 200.0),  # DDR/wide-IO reference at 45nm (~16-25 pJ/bit)
    lpddr5_pj_per_byte=(220.0, 160.0, 320.0), # ~20-40 pJ/bit off-chip DDR3/LPDDR
)


def sram_energy_per_byte(node: ProcessNodeSpec, capacity_bytes: float) -> Tuple[float, float, float]:
    """Interpolates banked-SRAM access energy (nom, min, max) in pJ/byte vs. capacity.

    Uses piecewise log-capacity interpolation across CACTI anchor points
    (32 KB -> 1 MB -> 16 MB -> 64 MB) to reflect wire/bitline & NoC scaling.
    """
    anchors_mb = np.array([32.0 / 1024.0, 1.0, 16.0, 64.0])
    anchors_nom = np.array([
        node.sram_32kb_pj_per_byte[0],
        node.sram_1mb_pj_per_byte[0],
        node.sram_16mb_pj_per_byte[0],
        node.sram_64mb_pj_per_byte[0],
    ])
    anchors_min = np.array([
        node.sram_32kb_pj_per_byte[1],
        node.sram_1mb_pj_per_byte[1],
        node.sram_16mb_pj_per_byte[1],
        node.sram_64mb_pj_per_byte[1],
    ])
    anchors_max = np.array([
        node.sram_32kb_pj_per_byte[2],
        node.sram_1mb_pj_per_byte[2],
        node.sram_16mb_pj_per_byte[2],
        node.sram_64mb_pj_per_byte[2],
    ])

    cap_mb = max(anchors_mb[0], min(capacity_bytes / (1024.0 * 1024.0), anchors_mb[-1]))
    x = np.log2(cap_mb)
    xs = np.log2(anchors_mb)
    return (
        float(np.interp(x, xs, anchors_nom)),
        float(np.interp(x, xs, anchors_min)),
        float(np.interp(x, xs, anchors_max)),
    )


# ---------------------------------------------------------------------------
# 2. Pinned ~3.5B-4B Reference Model Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    """Reference ~3.4B-4B-class architecture geometry (32 layers)."""

    n_layers: int = 32
    d_model: int = 2560
    # GQA geometry
    n_q_heads: int = 20
    n_kv_heads: int = 8
    d_head: int = 128
    # GDN geometry
    n_gdn_heads: int = 16
    d_k: int = 128
    d_v: int = 128
    # SwiGLU MLP
    d_ff: int = 9216
    # Static weight storage precision (bytes per param, e.g., 0.53125 for INT4-blk64, 2.0 for FP16)
    weight_bytes_per_param: float = 0.53125

    @property
    def gqa_proj_params_per_layer(self) -> int:
        q_dim = self.n_q_heads * self.d_head
        kv_dim = self.n_kv_heads * self.d_head
        return (
            self.d_model * q_dim       # W_q
            + self.d_model * kv_dim    # W_k
            + self.d_model * kv_dim    # W_v
            + q_dim * self.d_model     # W_o
        )

    @property
    def gdn_proj_params_per_layer(self) -> int:
        # Q, K, V, Gate/Beta projections + Output projection
        qk_dim = self.n_gdn_heads * self.d_k
        v_dim = self.n_gdn_heads * self.d_v
        return (
            self.d_model * qk_dim      # W_q
            + self.d_model * qk_dim    # W_k
            + self.d_model * v_dim     # W_v
            + v_dim * self.d_model     # W_o
            + self.d_model * (2 * self.n_gdn_heads)  # alpha, beta gates
        )

    @property
    def mlp_params_per_layer(self) -> int:
        return 3 * self.d_model * self.d_ff

    def total_static_weight_bytes(self, gdn_fraction: float = 0.0) -> int:
        n_gdn = round(self.n_layers * gdn_fraction)
        n_gqa = self.n_layers - n_gdn
        params = (
            n_gqa * (self.gqa_proj_params_per_layer + self.mlp_params_per_layer)
            + n_gdn * (self.gdn_proj_params_per_layer + self.mlp_params_per_layer)
        )
        return int(round(params * self.weight_bytes_per_param))


@dataclass(frozen=True)
class DeltaCodingConfig:
    """Full accounting for temporal delta-coding (y_t = y_{t-1} + W @ Delta_x_t).

    Models the exact hidden overheads:
      - Persistent (x_{t-1}, y_{t-1}) SRAM buffers per delta-coded projection
      - Separate sparsity on W_{q,k,v} (residual x_t) vs. W_o (attention output o_t)
      - Periodic dense refresh every K tokens to bound rounding accumulation
    """

    sparsity_qkv: float = 0.25   # Conservative realistic text sparsity (25% skipped channels)
    sparsity_wo: float = 0.15    # Attention/GDN output o_t fluctuates more than residual x_t
    refresh_period_k: int = 64   # Full dense recompute every 64 tokens
    buffer_bytes_per_elem: float = 2.0  # FP16 stored x_{t-1}, y_{t-1}


# ---------------------------------------------------------------------------
# 3. Byte-Traffic & Energy Ledger
# ---------------------------------------------------------------------------

@dataclass
class TokenCostResult:
    seq_len: int
    state_footprint_bytes: float
    state_bytes_moved_per_tok: float
    weight_bytes_moved_per_tok: float
    delta_overhead_bytes_per_tok: float
    state_energy_pj_nom: float
    state_energy_pj_min: float
    state_energy_pj_max: float
    total_energy_pj_nom: float
    total_energy_pj_min: float
    total_energy_pj_max: float
    spilled_to_dram: bool
    arithmetic_intensity_state: float
    arithmetic_intensity_total: float
    efficiency_flops_per_pj_state: float
    efficiency_flops_per_pj_total: float


def compute_tiered_energy(
    footprint_bytes: float,
    bytes_moved: float,
    sram_budget_bytes: float,
    node: ProcessNodeSpec,
    dram_tier: str = "hbm3e",
) -> Tuple[float, float, float, bool]:
    """Computes (nom, min, max) data-movement energy in pJ.

    Persistent SRAM residency rule:
      - If total active state fits within `sram_budget_bytes`, all state traffic
        is served from banked SRAM sized to `sram_budget_bytes`.
      - If active state overflows `sram_budget_bytes`, the spilled fraction
        must traverse off-chip DRAM/HBM every decode token (while still staging
        through local 32 KB tile SRAM).
    """
    dram_e = node.hbm3e_pj_per_byte if dram_tier == "hbm3e" else node.lpddr5_pj_per_byte
    local_e = node.sram_32kb_pj_per_byte

    if footprint_bytes <= sram_budget_bytes:
        # Banked SRAM energy scales with the active working-set footprint
        # placed in local banks (32 KB -> 1 MB -> 16 MB -> 64 MB).
        sram_e = sram_energy_per_byte(node, footprint_bytes)
        return (
            bytes_moved * sram_e[0],
            bytes_moved * sram_e[1],
            bytes_moved * sram_e[2],
            False,
        )

    # Overflow case: fit as much persistent state in on-chip SRAM as possible,
    # spill remainder to off-chip DRAM (which also stages into 32 KB tile SRAM).
    in_sram_frac = max(0.0, min(1.0, sram_budget_bytes / max(footprint_bytes, 1.0)))
    dram_frac = 1.0 - in_sram_frac
    sram_e = sram_energy_per_byte(node, sram_budget_bytes)

    nom = bytes_moved * (in_sram_frac * sram_e[0] + dram_frac * (dram_e[0] + local_e[0]))
    mn = bytes_moved * (in_sram_frac * sram_e[1] + dram_frac * (dram_e[1] + local_e[1]))
    mx = bytes_moved * (in_sram_frac * sram_e[2] + dram_frac * (dram_e[2] + local_e[2]))
    return nom, mn, mx, True


def evaluate_variant(
    variant: str,
    seq_len: int,
    cfg: ModelConfig,
    sram_budget_bytes: float,
    node: ProcessNodeSpec,
    batch_size: int = 1,
    dram_tier: str = "hbm3e",
    delta_cfg: DeltaCodingConfig | None = None,
) -> TokenCostResult:
    """Computes exact per-token bytes moved, energy, and roofline coordinates."""

    # Compute FLOPs per token for projections + MLP (same scale across variants)
    mlp_flops = 2 * cfg.n_layers * cfg.mlp_params_per_layer * batch_size

    if variant in ("gqa_fp16", "gqa_fp8"):
        kv_bytes = 2.0 if variant == "gqa_fp16" else 1.0
        # KV footprint across all layers & batch elements
        kv_per_tok_all_layers = 2 * cfg.n_kv_heads * cfg.d_head * kv_bytes * cfg.n_layers
        state_footprint = kv_per_tok_all_layers * seq_len * batch_size
        # Decode reads entire KV cache up to L plus writes new K,V token
        state_bytes_moved_batch = (
            kv_per_tok_all_layers * seq_len + kv_per_tok_all_layers
        ) * batch_size
        state_bytes_per_tok = state_bytes_moved_batch / batch_size

        # Attention FLOPs: Q*K^T (2*L*n_q*d) + P*V (2*L*n_q*d) per layer
        state_flops = 4 * cfg.n_layers * cfg.n_q_heads * cfg.d_head * seq_len * batch_size
        proj_flops = 2 * cfg.n_layers * cfg.gqa_proj_params_per_layer * batch_size
        weight_bytes_total = cfg.total_static_weight_bytes(gdn_fraction=0.0)
        # Weights are amortized across batch_size tokens generated in parallel
        weight_bytes_per_tok = weight_bytes_total / batch_size
        delta_overhead_bytes = 0.0
        use_int4_state_compute = False

    elif variant in ("gdn_unfused_fp16", "gdn_fused_fp16", "gdn_fused_int4", "gdn_delta_spike"):
        if variant == "gdn_fused_int4":
            state_b_per_elem = 0.5 + 4.0 / 64.0  # INT4 + FP32 scale per 64 elements (3.56x vs FP16)
            use_int4_state_compute = True
        else:
            state_b_per_elem = 2.0
            use_int4_state_compute = False

        # Fixed O(1) recurrent state S_t in R^{d_k x d_v} per head per layer
        single_state_bytes = cfg.n_layers * cfg.n_gdn_heads * cfg.d_k * cfg.d_v * state_b_per_elem
        state_footprint = single_state_bytes * batch_size

        # Unfused: 3 reads + 2 writes = 5 passes; Fused: 1 read + 1 write = 2 passes
        passes = 5.0 if variant == "gdn_unfused_fp16" else 2.0
        state_bytes_per_tok = single_state_bytes * passes
        # 7 * d_k * d_v FLOPs per head per step (retrieve, err, decay+outer, query)
        state_flops = 7 * cfg.n_layers * cfg.n_gdn_heads * cfg.d_k * cfg.d_v * batch_size
        proj_flops = 2 * cfg.n_layers * cfg.gdn_proj_params_per_layer * batch_size

        base_weight_bytes = cfg.total_static_weight_bytes(gdn_fraction=1.0)
        delta_overhead_bytes = 0.0

        if variant == "gdn_delta_spike":
            assert delta_cfg is not None
            # Delta coding reduces weight fetches ONLY on linear projections,
            # amortized with periodic dense refresh every K tokens.
            refresh_frac = 1.0 / delta_cfg.refresh_period_k
            qkv_params = cfg.n_layers * (
                cfg.d_model * (2 * cfg.n_gdn_heads * cfg.d_k + cfg.n_gdn_heads * cfg.d_v)
            )
            wo_params = cfg.n_layers * (cfg.n_gdn_heads * cfg.d_v * cfg.d_model)
            other_params = (
                cfg.n_layers * (cfg.gdn_proj_params_per_layer + cfg.mlp_params_per_layer)
                - qkv_params
                - wo_params
            )

            eff_qkv_keep = min(1.0, (1.0 - delta_cfg.sparsity_qkv) + refresh_frac)
            eff_wo_keep = min(1.0, (1.0 - delta_cfg.sparsity_wo) + refresh_frac)
            eff_weight_bytes = (
                qkv_params * eff_qkv_keep + wo_params * eff_wo_keep + other_params
            ) * cfg.weight_bytes_per_param
            weight_bytes_per_tok = eff_weight_bytes / batch_size

            # Full buffer accounting: store & update x_{t-1}, y_{t-1} for QKV,
            # and o_{t-1}, y_{o,t-1} for W_o (1 read + 1 write per token in SRAM).
            qkv_out_dim = 2 * cfg.n_gdn_heads * cfg.d_k + cfg.n_gdn_heads * cfg.d_v
            wo_in_dim = cfg.n_gdn_heads * cfg.d_v
            buf_elems_per_layer = (
                cfg.d_model + qkv_out_dim    # shared x_{t-1} + y_{qkv, t-1}
                + wo_in_dim + cfg.d_model    # o_{t-1} + y_{wo, t-1}
            )
            buf_bytes = cfg.n_layers * buf_elems_per_layer * delta_cfg.buffer_bytes_per_elem
            state_footprint += buf_bytes * batch_size
            # Read prev buffers + write updated buffers
            delta_overhead_bytes = 2.0 * buf_bytes
            # Effective projection FLOPs reduced only on skipped weights (non-refresh)
            proj_flops = int(
                2 * (qkv_params * eff_qkv_keep + wo_params * eff_wo_keep + other_params - cfg.n_layers * cfg.mlp_params_per_layer) * batch_size
            )
        else:
            weight_bytes_per_tok = base_weight_bytes / batch_size

    elif variant == "hybrid_3to1_fp16":
        # 24 GDN layers (3/4) + 8 GQA layers (1/4)
        n_gdn = int(0.75 * cfg.n_layers)
        n_gqa = cfg.n_layers - n_gdn
        gdn_state = n_gdn * cfg.n_gdn_heads * cfg.d_k * cfg.d_v * 2.0
        gqa_per_tok = 2 * cfg.n_kv_heads * cfg.d_head * 2.0 * n_gqa
        state_footprint = (gdn_state + gqa_per_tok * seq_len) * batch_size
        state_bytes_per_tok = (2.0 * gdn_state) + gqa_per_tok * (seq_len + 1)
        state_flops = (
            7 * n_gdn * cfg.n_gdn_heads * cfg.d_k * cfg.d_v
            + 4 * n_gqa * cfg.n_q_heads * cfg.d_head * seq_len
        ) * batch_size
        proj_flops = 2 * (
            n_gdn * cfg.gdn_proj_params_per_layer + n_gqa * cfg.gqa_proj_params_per_layer
        ) * batch_size
        weight_bytes_per_tok = cfg.total_static_weight_bytes(gdn_fraction=0.75) / batch_size
        delta_overhead_bytes = 0.0
        use_int4_state_compute = False

    else:
        raise ValueError(f"Unknown variant: {variant}")

    # Data-movement energy for dynamic state (+ delta buffer overhead if applicable)
    dynamic_bytes = state_bytes_per_tok + delta_overhead_bytes
    st_nom, st_min, st_max, spilled = compute_tiered_energy(
        footprint_bytes=state_footprint,
        bytes_moved=dynamic_bytes,
        sram_budget_bytes=sram_budget_bytes,
        node=node,
        dram_tier=dram_tier,
    )

    # Static weights (~1.8 GB INT4-blk64): stream from off-chip DRAM into 32 KB tile SRAM
    dram_e = node.hbm3e_pj_per_byte if dram_tier == "hbm3e" else node.lpddr5_pj_per_byte
    local_e = node.sram_32kb_pj_per_byte
    wt_nom = weight_bytes_per_tok * (dram_e[0] + local_e[0])
    wt_min = weight_bytes_per_tok * (dram_e[1] + local_e[1])
    wt_max = weight_bytes_per_tok * (dram_e[2] + local_e[2])

    # Add compute energy (per token amortized)
    state_flops_per_tok = state_flops / batch_size
    total_flops_per_tok = (state_flops + proj_flops + mlp_flops) / batch_size

    c_state_nom = node.int4_pj_per_flop_nom if use_int4_state_compute else node.fp16_pj_per_flop_nom
    c_state_rng = node.int4_pj_per_flop_range if use_int4_state_compute else node.fp16_pj_per_flop_range

    state_e_nom = st_nom + state_flops_per_tok * c_state_nom
    state_e_min = st_min + state_flops_per_tok * c_state_rng[0]
    state_e_max = st_max + state_flops_per_tok * c_state_rng[1]

    # Projection & MLP compute uses INT4/FP16 mixed; assume FP16 MACs after dequant
    other_compute_nom = ((proj_flops + mlp_flops) / batch_size) * node.fp16_pj_per_flop_nom
    other_compute_min = ((proj_flops + mlp_flops) / batch_size) * node.fp16_pj_per_flop_range[0]
    other_compute_max = ((proj_flops + mlp_flops) / batch_size) * node.fp16_pj_per_flop_range[1]

    tot_e_nom = state_e_nom + wt_nom + other_compute_nom
    tot_e_min = state_e_min + wt_min + other_compute_min
    tot_e_max = state_e_max + wt_max + other_compute_max

    ai_state = state_flops_per_tok / max(dynamic_bytes, 1.0)
    ai_total = total_flops_per_tok / max(dynamic_bytes + weight_bytes_per_tok, 1.0)

    eff_state = state_flops_per_tok / max(state_e_nom, 1e-9)
    eff_total = total_flops_per_tok / max(tot_e_nom, 1e-9)

    return TokenCostResult(
        seq_len=seq_len,
        state_footprint_bytes=state_footprint,
        state_bytes_moved_per_tok=state_bytes_per_tok,
        weight_bytes_moved_per_tok=weight_bytes_per_tok,
        delta_overhead_bytes_per_tok=delta_overhead_bytes,
        state_energy_pj_nom=state_e_nom,
        state_energy_pj_min=state_e_min,
        state_energy_pj_max=state_e_max,
        total_energy_pj_nom=tot_e_nom,
        total_energy_pj_min=tot_e_min,
        total_energy_pj_max=tot_e_max,
        spilled_to_dram=spilled,
        arithmetic_intensity_state=ai_state,
        arithmetic_intensity_total=ai_total,
        efficiency_flops_per_pj_state=eff_state,
        efficiency_flops_per_pj_total=eff_total,
    )


# ---------------------------------------------------------------------------
# 4. Plotting & Reporting
# ---------------------------------------------------------------------------

def plot_sram_spill_cliff(
    seq_lens: List[int],
    cfg: ModelConfig,
    node: ProcessNodeSpec,
    sram_budget_mb: float,
    out_path: Path,
    dram_tier: str = "hbm3e",
    delta_cfg: DeltaCodingConfig | None = None,
) -> None:
    """Generates Plot 1: State Bytes, Energy Spill Cliff (w/ sensitivity bands), and B=1 vs B=16."""
    sram_bytes = sram_budget_mb * 1024 * 1024
    delta_cfg = delta_cfg or DeltaCodingConfig()

    variants = [
        ("gqa_fp16", "GQA (FP16 KV) — O(L)", "#d62728", "-", "o"),
        ("gqa_fp8", "GQA (FP8 KV) — O(L)", "#ff7f0e", "--", "s"),
        ("hybrid_3to1_fp16", "3:1 Hybrid (24 GDN + 8 GQA)", "#9467bd", "-.", "^"),
        ("gdn_unfused_fp16", "GDN Unfused FP16 (3-pass)", "#8c564b", ":", "d"),
        ("gdn_fused_fp16", "GDN Fused FP16 (1-pass)", "#1f77b4", "-", "o"),
        ("gdn_fused_int4", "GDN Fused INT4-blk64", "#2ca02c", "-", "P"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # --- Panel A: Dynamic State Footprint vs On-Chip SRAM Capacity ---
    ax0 = axes[0]
    for key, label, color, ls, marker in variants:
        if key == "gdn_unfused_fp16":
            continue  # Same footprint as fused FP16
        fps_mb = [
            evaluate_variant(key, L, cfg, sram_bytes, node, batch_size=1, dram_tier=dram_tier).state_footprint_bytes / (1024 ** 2)
            for L in seq_lens
        ]
        ax0.plot(seq_lens, fps_mb, label=label, color=color, linestyle=ls, marker=marker, markersize=4.5, lw=2.0)

    ax0.axhline(16.0, color="#555555", ls=":", lw=1.2)
    ax0.text(seq_lens[0] * 1.1, 17.8, "16 MB SRAM", fontsize=8.5, color="#444444")
    ax0.axhline(sram_budget_mb, color="#111111", ls="--", lw=1.5)
    ax0.text(seq_lens[0] * 1.1, sram_budget_mb * 1.12, f"{sram_budget_mb:g} MB Chip SRAM Ceiling", fontsize=8.5, fontweight="bold", color="#111111")

    ax0.set_xscale("log", base=2)
    ax0.set_yscale("log", base=2)
    ax0.set_xticks(seq_lens)
    ax0.set_xticklabels([f"{L//1024}K" if L >= 1024 else str(L) for L in seq_lens], fontsize=8)
    ax0.set_title("A. Active State Footprint vs. SRAM Budget (B=1)", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Context Length L (tokens)", fontsize=9.5)
    ax0.set_ylabel("Persistent State Footprint (MB, log2)", fontsize=9.5)
    ax0.grid(True, which="both", alpha=0.22)
    ax0.legend(fontsize=7.8, loc="upper left", frameon=True)

    # --- Panel B: Dynamic State Energy per Token (with process-node sensitivity bands) ---
    ax1 = axes[1]
    for key, label, color, ls, marker in variants:
        res = [evaluate_variant(key, L, cfg, sram_bytes, node, batch_size=1, dram_tier=dram_tier) for L in seq_lens]
        nom = np.array([r.state_energy_pj_nom / 1e6 for r in res])  # uJ/token
        mn = np.array([r.state_energy_pj_min / 1e6 for r in res])
        mx = np.array([r.state_energy_pj_max / 1e6 for r in res])
        ax1.plot(seq_lens, nom, label=label, color=color, linestyle=ls, marker=marker, markersize=4.5, lw=2.0)
        ax1.fill_between(seq_lens, mn, mx, color=color, alpha=0.14)

    # Compute exact GQA FP16 and FP8 spill thresholds dynamically for the configured chip/model
    kv_tok_fp16 = 2 * cfg.n_kv_heads * cfg.d_head * 2.0 * cfg.n_layers
    kv_tok_fp8 = 2 * cfg.n_kv_heads * cfg.d_head * 1.0 * cfg.n_layers
    spill_fp16 = sram_bytes / max(kv_tok_fp16, 1.0)
    spill_fp8 = sram_bytes / max(kv_tok_fp8, 1.0)
    if seq_lens[0] <= spill_fp16 <= seq_lens[-1]:
        ax1.axvline(spill_fp16, color="#d62728", ls=":", lw=1.2, alpha=0.8)
        ax1.text(spill_fp16 * 0.90, 4800, f"GQA FP16\nspills @ {int(round(spill_fp16))}", fontsize=7.8, color="#d62728", ha="right")
    if seq_lens[0] <= spill_fp8 <= seq_lens[-1]:
        ax1.axvline(spill_fp8, color="#ff7f0e", ls=":", lw=1.2, alpha=0.8)
        ax1.text(spill_fp8 * 1.11, 1200, f"GQA FP8\nspills @ {int(round(spill_fp8))}", fontsize=7.8, color="#cc5a00", ha="left")

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(seq_lens)
    ax1.set_xticklabels([f"{L//1024}K" if L >= 1024 else str(L) for L in seq_lens], fontsize=8)
    ax1.set_title(f"B. Dynamic State Energy/Token ({sram_budget_mb:g} MB SRAM, {node.name.split()[0]} Band)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Context Length L (tokens)", fontsize=9.5)
    ax1.set_ylabel("State Energy / Token (uJ, log)", fontsize=9.5)
    ax1.grid(True, which="both", alpha=0.22)
    ax1.legend(fontsize=7.6, loc="upper left", frameon=True)

    # --- Panel C: Total Token Energy (Weights + State) at B=1 vs B=16 ---
    ax2 = axes[2]
    for batch_sz, ls_suffix, alpha_val in [(1, "-", 1.0), (16, "--", 0.85)]:
        for key, lbl_base, color in [
            ("gqa_fp16", "GQA FP16", "#d62728"),
            ("gdn_fused_fp16", "GDN Fused FP16", "#1f77b4"),
            ("gdn_delta_spike", f"GDN + DeltaSpike ({int(delta_cfg.sparsity_qkv*100)}%/{int(delta_cfg.sparsity_wo*100)}%)", "#17becf"),
        ]:
            if batch_sz == 16 and key == "gdn_delta_spike":
                continue  # Keep panel C clean
            res = [
                evaluate_variant(key, L, cfg, sram_bytes, node, batch_size=batch_sz, dram_tier=dram_tier, delta_cfg=delta_cfg)
                for L in seq_lens
            ]
            tot_mj = np.array([r.total_energy_pj_nom / 1e9 for r in res])  # mJ/token
            ax2.plot(
                seq_lens, tot_mj,
                label=f"{lbl_base} (B={batch_sz})",
                color=color, linestyle=ls_suffix, lw=2.0, alpha=alpha_val,
                marker="o" if batch_sz == 1 else "^", markersize=4.0,
            )

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(seq_lens)
    ax2.set_xticklabels([f"{L//1024}K" if L >= 1024 else str(L) for L in seq_lens], fontsize=8)
    ax2.set_title("C. Total Energy/Token (Weights + State): B=1 vs. B=16", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Context Length L (tokens)", fontsize=9.5)
    ax2.set_ylabel("Total Energy / Token (mJ, log)", fontsize=9.5)
    ax2.grid(True, which="both", alpha=0.22)
    ax2.legend(fontsize=7.6, loc="center left", bbox_to_anchor=(0.01, 0.42), frameon=True)

    fig.suptitle(
        f"axon-bench Module 1: Banked-SRAM Residency & The KV-Cache Spill Cliff "
        f"({cfg.n_layers}L Model, {sram_budget_mb:g} MB On-Chip SRAM, {dram_tier.upper()} Off-Chip)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_energy_roofline(
    cfg: ModelConfig,
    node: ProcessNodeSpec,
    sram_budget_mb: float,
    out_path: Path,
    dram_tier: str = "hbm3e",
) -> None:
    """Generates Plot 2: Energy-Modified Roofline eta(AI) = 1 / (eps_compute + eps_mem / AI)."""
    ai_grid = np.logspace(-1, 3, 400)  # FLOPs / Byte from 0.1 to 1000

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
    fig.patch.set_facecolor("white")

    # Memory tier ceilings using FP16 compute floor + tier memory energy
    tiers = [
        ("32 KB Local SRAM Bank", node.sram_32kb_pj_per_byte, "#2ca02c", "-"),
        ("16 MB Banked SRAM + Mesh", node.sram_16mb_pj_per_byte, "#1f77b4", "-"),
        ("64 MB Banked SRAM + NoC", node.sram_64mb_pj_per_byte, "#17becf", "--"),
        ("Off-Chip HBM3e", node.hbm3e_pj_per_byte, "#ff7f0e", "-"),
        ("Off-Chip LPDDR5", node.lpddr5_pj_per_byte, "#d62728", ":"),
    ]

    eps_c = node.fp16_pj_per_flop_nom
    for label, mem_tuple, color, ls in tiers:
        nom_m, min_m, max_m = mem_tuple
        eta_nom = 1.0 / (eps_c + nom_m / ai_grid)
        eta_hi = 1.0 / (node.fp16_pj_per_flop_range[0] + min_m / ai_grid)
        eta_lo = 1.0 / (node.fp16_pj_per_flop_range[1] + max_m / ai_grid)
        ax.plot(ai_grid, eta_nom, label=f"{label} ({nom_m:.1f} pJ/B)", color=color, ls=ls, lw=2.1)
        ax.fill_between(ai_grid, eta_lo, eta_hi, color=color, alpha=0.10)

    # Also plot INT4 compute ceiling for 16 MB SRAM
    eta_int4 = 1.0 / (node.int4_pj_per_flop_nom + node.sram_16mb_pj_per_byte[0] / ai_grid)
    ax.plot(ai_grid, eta_int4, label="16 MB SRAM + INT4 MAC Ceiling", color="#2ca02c", ls="-.", lw=1.6)

    # Operating points (State/KV scan kernels at B=1, L=4096 and L=16384)
    sram_bytes = sram_budget_mb * 1024 * 1024
    op_points = [
        ("GQA FP16 KV (L=4K, spilled)", "gqa_fp16", 4096, "#d62728", "o", (-18, -32)),
        ("GQA FP8 KV (L=16K, spilled)", "gqa_fp8", 16384, "#ff7f0e", "s", (12, -10)),
        ("GDN Unfused FP16 (3-pass)", "gdn_unfused_fp16", 4096, "#8c564b", "d", (-45, 22)),
        ("GDN Fused FP16 (1-pass SRAM)", "gdn_fused_fp16", 4096, "#1f77b4", "o", (12, -10)),
        ("GDN Fused INT4-blk64 (SRAM)", "gdn_fused_int4", 4096, "#2ca02c", "P", (12, -12)),
    ]

    for lbl, key, L, color, marker, offset in op_points:
        r = evaluate_variant(key, L, cfg, sram_bytes, node, batch_size=1, dram_tier=dram_tier)
        ax.scatter(
            [r.arithmetic_intensity_state],
            [r.efficiency_flops_per_pj_state],
            color=color, marker=marker, s=95, zorder=6, edgecolors="black", linewidths=0.8,
        )
        ax.annotate(
            f"{lbl}\n({r.arithmetic_intensity_state:.2f} FLOP/B, {r.efficiency_flops_per_pj_state:.2f} FLOP/pJ)",
            xy=(r.arithmetic_intensity_state, r.efficiency_flops_per_pj_state),
            xytext=offset, textcoords="offset points",
            fontsize=8.0, fontweight="bold", color=color,
            arrowprops=dict(arrowstyle="->", color=color, lw=0.9),
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.2, 500)
    ax.set_ylim(0.01, 60)
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte Moved)", fontsize=10.5)
    ax.set_ylabel("Energy Efficiency (FLOPs / pJ)", fontsize=10.5)
    ax.set_title(
        f"axon-bench Energy-Modified Roofline: Memory-Tier Ceilings vs. Decode Operating Points ({node.name.split()[0]})",
        fontsize=11.5, fontweight="bold",
    )
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(fontsize=8.3, loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def print_summary_table(
    cfg: ModelConfig,
    nodes: List[ProcessNodeSpec],
    sram_mb: float = 64.0,
    dram_tier: str = "hbm3e",
    delta_cfg: DeltaCodingConfig | None = None,
) -> None:
    """Prints crisp numerical summary for verification."""
    sram_bytes = sram_mb * 1024 * 1024
    delta_cfg = delta_cfg or DeltaCodingConfig()
    print(f"\n=== axon-bench Phase 1 Summary ({cfg.n_layers}L Model, {sram_mb:g} MB SRAM, {dram_tier.upper()}) ===")
    print(f"Static weights (GQA / GDN): {cfg.total_static_weight_bytes(0.0)/1e9:.2f} GB / {cfg.total_static_weight_bytes(1.0)/1e9:.2f} GB")

    for node in nodes:
        print(f"\n--- Process Node: {node.name} ---")
        header = f"{'Variant':<24} {'L':>6} {'B':>3} {'State(MB)':>10} {'Spill?':>7} {'State uJ':>10} {'Total mJ':>10} {'AI_st':>7} {'FLOP/pJ':>8}"
        print(header)
        print("-" * len(header))
        for L in (256, 512, 1024, 4096, 16384):
            for var in ("gqa_fp16", "gqa_fp8", "hybrid_3to1_fp16", "gdn_unfused_fp16", "gdn_fused_fp16", "gdn_fused_int4", "gdn_delta_spike"):
                if L in (256, 1024) and var.startswith("gdn"):
                    continue
                r = evaluate_variant(var, L, cfg, sram_bytes, node, batch_size=1, dram_tier=dram_tier, delta_cfg=delta_cfg)
                print(
                    f"{var:<24} {L:>6} {1:>3} {r.state_footprint_bytes/(1024**2):>10.2f} "
                    f"{str(r.spilled_to_dram):>7} {r.state_energy_pj_nom/1e6:>10.2f} "
                    f"{r.total_energy_pj_nom/1e9:>10.2f} {r.arithmetic_intensity_state:>7.2f} "
                    f"{r.efficiency_flops_per_pj_state:>8.3f}"
                )
        # B=16 comparison at L=16384
        for var in ("gqa_fp16", "gdn_fused_fp16", "gdn_fused_int4"):
            r = evaluate_variant(var, 16384, cfg, sram_bytes, node, batch_size=16, dram_tier=dram_tier, delta_cfg=delta_cfg)
            print(
                f"{var+' (B=16)':<24} {16384:>6} {16:>3} {r.state_footprint_bytes/(1024**2):>10.2f} "
                f"{str(r.spilled_to_dram):>7} {r.state_energy_pj_nom/1e6:>10.2f} "
                f"{r.total_energy_pj_nom/1e9:>10.2f} {r.arithmetic_intensity_state:>7.2f} "
                f"{r.efficiency_flops_per_pj_state:>8.3f}"
            )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="axon-bench Phase 1: Banked-SRAM vs. DRAM Energy & Roofline Simulator")
    p.add_argument("--sram-mb", type=float, default=64.0, help="Total persistent on-chip SRAM capacity (MB)")
    p.add_argument("--dram", choices=["hbm3e", "lpddr5"], default="hbm3e", help="Off-chip DRAM tier")
    p.add_argument("--node", choices=["5nm", "45nm", "both"], default="both", help="Process node table(s) to print (plots use 5nm unless --node 45nm)")
    p.add_argument("--layers", type=int, default=32, help="Number of transformer/GDN layers")
    p.add_argument("--d-model", type=int, default=2560, help="Model hidden dimension")
    p.add_argument("--q-heads", type=int, default=20, help="GQA query heads")
    p.add_argument("--kv-heads", type=int, default=8, help="GQA KV heads")
    p.add_argument("--gdn-heads", type=int, default=16, help="GDN recurrent heads")
    p.add_argument("--d-head", type=int, default=128, help="Per-head dimension (d_k = d_v = d_head)")
    p.add_argument("--d-ff", type=int, default=9216, help="SwiGLU MLP intermediate dimension")
    p.add_argument("--weight-bytes", type=float, default=0.53125, help="Bytes per static weight parameter (default: INT4-blk64 = 0.53125)")
    p.add_argument("--sparsity-qkv", type=float, default=0.25, help="Delta sparsity on W_{q,k,v} (0..1)")
    p.add_argument("--sparsity-wo", type=float, default=0.15, help="Delta sparsity on W_o (0..1)")
    p.add_argument("--refresh-k", type=int, default=64, help="Periodic dense refresh period K (tokens)")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "plots", help="Output directory for PNG plots")
    p.add_argument("--no-plots", action="store_true", help="Print table only without writing PNG files")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ModelConfig(
        n_layers=args.layers,
        d_model=args.d_model,
        n_q_heads=args.q_heads,
        n_kv_heads=args.kv_heads,
        d_head=args.d_head,
        n_gdn_heads=args.gdn_heads,
        d_k=args.d_head,
        d_v=args.d_head,
        d_ff=args.d_ff,
        weight_bytes_per_param=args.weight_bytes,
    )
    delta_cfg = DeltaCodingConfig(
        sparsity_qkv=args.sparsity_qkv,
        sparsity_wo=args.sparsity_wo,
        refresh_period_k=args.refresh_k,
    )
    nodes = (
        [NODE_5NM_7NM] if args.node == "5nm"
        else [NODE_45NM_HOROWITZ] if args.node == "45nm"
        else [NODE_5NM_7NM, NODE_45NM_HOROWITZ]
    )
    plot_node = NODE_45NM_HOROWITZ if args.node == "45nm" else NODE_5NM_7NM

    seq_lens = [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    print_summary_table(cfg, nodes, sram_mb=args.sram_mb, dram_tier=args.dram, delta_cfg=delta_cfg)

    if not args.no_plots:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        plot_sram_spill_cliff(seq_lens, cfg, plot_node, args.sram_mb, args.out_dir / "sram_spill_cliff.png", dram_tier=args.dram, delta_cfg=delta_cfg)
        plot_energy_roofline(cfg, plot_node, args.sram_mb, args.out_dir / "energy_roofline.png", dram_tier=args.dram)
        print(f"\nSaved plots to:\n  - {args.out_dir / 'sram_spill_cliff.png'}\n  - {args.out_dir / 'energy_roofline.png'}")


if __name__ == "__main__":
    main()
