# `axon-bench`: SRAM-Resident Recurrent Inference & Energy-Roofline Co-Design

> **Plain-English Summary:**  
> Modern AI models are like a chef who has to walk out to a distant warehouse (off-chip DRAM/HBM) to re-read an ever-growing notebook of every past word just to write **one next word**. Most of the electricity and time is spent walking back and forth, not actually cooking.
>
> `axon-bench` is a pre-silicon blueprint and stress-test evaluating three hardware–math co-design ideas:
> 1. **Keep a compact scratchpad on the counter (SRAM residency):** Replace the growing `O(L)` KV cache with a fixed-size `O(1)` brain-inspired recurrent state (Gated DeltaNet) that stays next to the processor.
> 2. **Only work when something changes (Delta-spiking):** Skip multiplies and weight fetches on channels that barely changed from the previous token—and test honestly whether that actually holds up on discrete text.
> 3. **Shrink the numbers safely (4-bit stability):** Compress the recurrent state down to 4 bits so more fits in local SRAM—and pinpoint the exact numerical failure modes over `16K` token horizons.
>
> *Under the hood: a CACTI/Horowitz-calibrated banked-SRAM vs. HBM3e energy-roofline simulator (`energy_roofline.py`) paired with controlled PyTorch numerical stability and delta-sparsity ablations (`delta_quant_stability.py`).*

---

## Methodology & Precedent

Public GPU leaderboards (MLPerf, Artificial Analysis) benchmark finished models on fixed GPU memory hierarchies, obscuring internal SRAM vs. DRAM energy and penalizing unstructured sparsity via warp divergence. Following established pre-silicon hardware–software co-design practice:

- **MIT Timeloop / Accelergy:** Banked-SRAM capacity scaling (`32 KB → 1 MB → 16 MB → 64 MB`) vs. off-chip DRAM/HBM access energy across explicit CMOS process nodes (`45nm` Horowitz baseline + `5nm/7nm` CACTI-scaled bands).
- **Energy-Modified Roofline:** Exact efficiency ceiling (`FLOPs/pJ` vs. `FLOPs/Byte`):

```text
η(AI) = 1 / (ε_compute + ε_mem / AI)   [FLOPs / pJ]
```

- **NeuroBench / Event-Driven Accounting:** Measuring activation sparsity independently of dense GPU wall-clock time, with full `(x_{t-1}, y_{t-1})` buffer and periodic-refresh overhead included.

---

## Repository Structure

```text
axon-bench/
├── energy_roofline.py            # Phase 1: Banked-SRAM vs. DRAM energy & roofline simulator
├── delta_quant_stability.py      # Phase 2: 16K recurrent quantization & delta-sparsity ablations
├── kernel_audit.py               # Phase 3: CUDA/Triton Packed INT4 + scale-decoupled kernel audit
├── tests/
│   └── test_axon_bench.py        # Automated invariant & parity test suite
├── plots/
│   ├── sram_spill_cliff.png          # Plot 1: State footprint, spill cliff & B=1 vs B=16 energy
│   ├── energy_roofline.png           # Plot 2: Energy-modified roofline (FLOPs/pJ vs FLOPs/Byte)
│   ├── recurrent_quant_stability.png # Plot 3: MQAR recall, cosine similarity & ||S_t||_F drift
│   └── delta_sparsity_pareto.png     # Plot 4: Discrete text vs. smooth signal delta-sparsity
└── requirements.txt
```

---

## Quickstart & Custom Hardware/Model Testing

```bash
pip install -r requirements.txt

# Phase 1: Generate Plots 1 & 2 + 5nm/7nm & 45nm summary tables
python3 energy_roofline.py

# Test a custom chip (e.g. 16 MB SRAM edge NPU on LPDDR5 with a 24-layer model)
python3 energy_roofline.py --sram-mb 16 --dram lpddr5 --layers 24 --d-model 2048 --no-plots

# Phase 2: Validate FP8/BF16/FP16 parity and run 16K quant & delta-sparsity ablations (Plots 3 & 4)
python3 delta_quant_stability.py

# Audit real hidden-state activations exported from any HuggingFace/PyTorch model
python3 delta_quant_stability.py --mode audit_activations --activations-pt path/to/hidden_states.pt

# Phase 3: Validate packed INT4 reference math on CPU (or benchmark on CUDA GPU)
python3 kernel_audit.py --dry-run-cpu

# Run automated invariant tests (~4s)
pytest -q
```

---

## Key Results

### 1. Banked-SRAM Residency & The KV-Cache Spill Cliff (`energy_roofline.py`)

Evaluating a 32-layer ~3.5B-class model (`d_model = 2560`, `n_kv = 8`, `d_head = 128` for GQA vs. `16` heads `d_k = d_v = 128` for GDN) with **64 MB on-chip banked SRAM** and **HBM3e off-chip memory** (`5nm/7nm` nominal):

![Banked-SRAM Residency and KV-Cache Spill Cliff](plots/sram_spill_cliff.png)

| Variant (`L = 16,384`) | Batch | State Footprint | Spills Off-Chip? | Modeled State Energy / Tok | Modeled Total Energy / Tok (Weights + State) | Modeled State Efficiency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GQA (FP16 KV)** | 1 | `2,048 MB` | Yes (at `L = 512`) | `85,082 μJ` | `147.08 mJ` | `0.063 FLOP/pJ` |
| **GQA (FP8 KV)** | 1 | `1,024 MB` | Yes (at `L = 1024`) | `41,647 μJ` | `103.65 mJ` | `0.129 FLOP/pJ` |
| **3:1 Hybrid (24 GDN + 8 GQA)** | 1 | `524 MB` | Yes (at `L ≈ 1664`) | `20,393 μJ` | `83.81 mJ` | `0.068 FLOP/pJ` |
| **GDN Unfused FP16 (3-pass)** | 1 | `16.0 MB` | **No** | `191.9 μJ` | `64.08 mJ` | `0.306 FLOP/pJ` |
| **GDN Fused FP16 (1-pass)** | 1 | `16.0 MB` | **No** | `81.2 μJ` | `63.96 mJ` | `0.724 FLOP/pJ` |
| **GDN Fused INT4-blk64** | 1 | **`4.50 MB`** | **No** | **`17.5 μJ`** | `63.90 mJ` | **`3.359 FLOP/pJ`** |
| **GQA (FP16 KV)** | 16 | `32,768 MB` | Yes | `87,388 μJ` | `91.93 mJ` | `0.061 FLOP/pJ` |
| **GDN Fused FP16 (1-pass)** | 16 | `256.0 MB` | Yes (`> 64 MB`) | `1,057 μJ` | `5.74 mJ` | `0.056 FLOP/pJ` |
| **GDN Fused INT4-blk64** | 16 | `72.0 MB` | Slight (`> 64 MB`) | `75.8 μJ` | **`4.76 mJ`** | `0.775 FLOP/pJ` |

- **Modeled Total Energy (Weights + State, Analytical Model):** At `B = 1`, streaming `1.56 GB` of static INT4 weights from HBM3e (`~63.9 mJ/tok`) dominates short contexts until KV spill overtakes weights at `L ≥ 4K–16K`, yielding a **`2.30×`** modeled total energy reduction at `L = 16K` (`147.08 mJ → 63.90 mJ`, GQA FP16 vs. GDN INT4-blk64). At `B = 16`, weight reads amortize `16×`, yielding a **`~19.3×` modeled total energy reduction** (`91.93 mJ → 4.76 mJ`) while INT4-blk64 cuts `B = 16` GDN state energy `~14.0×` vs. FP16 GDN (`1,057 μJ → 75.8 μJ`).
- **Modeled State-Only Spill Cliff (Different Architectures, Not Quality-Matched):** Crossing 64 MB at `L = 512 → 1024` jumps modeled GQA FP16 state energy **~10.9×** (`276.5 μJ → 3,014.4 μJ`). By `16K` tokens, modeled **state-only** energy for on-chip INT4-blk64 GDN is **~4,867× lower** than spilled FP16 GQA KV (`17.5 μJ` vs. `85,082 μJ`); note this compares distinct sequence-mixing architectures rather than perplexity-matched models.

![Energy-Modified Roofline](plots/energy_roofline.png)

---

### 2. Recurrent State Quantization: Decay Stalling & The Scale-Decoupled Fix (`delta_quant_stability.py`)

Evaluating Multi-Query Associative Recall (MQAR) with `M = 24` stored pairs in `d_k = d_v = 128` (`M ≪ d_k` to isolate numerical precision from capacity limits) across `L ∈ [512, 16384]`:

![Recurrent State Quantization Stability](plots/recurrent_quant_stability.png)

- **Hidden Failure Mode ("Decay Stalling & Upward Ratchet"):** When `α_t = 0.99993` multiplies `S_{t-1}` and re-quantizes every step with round-to-nearest, the change `0.00007 · S_{t-1}` falls below `0.5 ULP` in low precision—halting exponential decay. Combined with background noise nudging values across rounding boundaries, step-wise **INT4 (Per-Tensor)** and **INT4 (Block-64)** states swell to **`12.0×–12.3×` FP32 norm** at `L = 16K` and collapse in cosine similarity (`0.553` and `0.490`), even while 128-dim top-1 retrieval accuracy still reads `100%`.
- **Hardware Fix (`INT4 Blk64 Scale-Decay`):** Applying `α_t` directly to the continuous per-64-element block scale (`s_blk ← α_t · s_blk` in FP32) and only re-quantizing INT4 nibbles on salient writes (`β_t ≥ 0.05`) eliminates the ratchet: `16K` norm drops from **`12.34× → 2.04×`** and cosine similarity jumps from **`0.490 → 0.812`** (`0.919` at `8K`).

---

### 3. Temporal Delta-Sparsity on Discrete Text vs. Smooth Signals (`delta_quant_stability.py`)

Following Neil et al. (2017) and Gao et al. (2018), we trained a 2-layer causal-`Conv1d` Gated DeltaNet to `100.0%` baseline recall on non-repeating discrete-token MQAR and evaluated inference-time delta-coding (`y_t = y_{t-1} + W · mask(Δx_t, θ)`) against a smooth correlated signal (`ρ = 0.96`):

![Temporal Delta-Sparsity Pareto Frontier](plots/delta_sparsity_pareto.png)

- **Honest Negative/Modest Result for Text:** At safe thresholds (`θ = 0.20–0.35`), smooth correlated streams skip **56.2%–75.0%** of operations, whereas non-repeating discrete token projections skip only **18.3%–28.6%** on `W_{q,k,v}` (`39.2%–54.8%` on `W_o`). Combined with `(x_{t-1}, y_{t-1})` SRAM buffers and periodic dense refresh (`K = 64`), delta-coding saves only **~4.8%** total `B = 1` energy in `energy_roofline.py` (`63.96 mJ → 60.92 mJ`).

#### Real LLM Hidden-State Audit (`Qwen/Qwen2.5-0.5B-Instruct`)

To validate this beyond synthetic MQAR, we hooked real `input_layernorm` residual activations across early (`L1`), middle (`L12`), and deep (`L22`) layers of `Qwen/Qwen2.5-0.5B-Instruct` on natural English prose (`168` tokens) and Python code (`192` tokens) using `--mode audit_activations` (which layer-normalizes the captured states and measures single-layer output `Rel L2` error through a synthetic `D × D` projection `W`, rather than end-to-end model perplexity):

| Qwen2.5-0.5B Layer | Adj-Token Cosine (Eng / Code) | `θ = 0.10` Skipped (`Rel L2` 1.7–2.6%) | `θ = 0.20` Skipped (`Rel L2` 4.6–6.9%) | `θ = 0.35` Skipped (`Rel L2` 10–14%) |
| :--- | :---: | :---: | :---: | :---: |
| **Layer 1 (Early)** | `0.159` / `0.169` | `8.4%` / `8.7%` | `16.3%` / `17.2%` | `27.9%` / `29.5%` |
| **Layer 12 (Middle)** | `0.540` / `0.551` | `12.5%` / `13.2%` | `24.3%` / `25.3%` | `39.8%` / `40.4%` |
| **Layer 22 (Deep)** | `0.417` / `0.428` | `20.8%` / `17.6%` | `39.2%` / `33.7%` | `59.7%` / `53.6%` |

- **Layer-wise takeaway:** Early token transitions are nearly orthogonal (`cos = 0.16–0.17`), keeping safe sparsity low (`8%–17%`). Mid-network layers average **`24.3%–25.3%`** at `θ = 0.20`—empirically matching our Phase 1 baseline (`25%` QKV sparsity). Deep layers reach `34%–39%` at `θ = 0.20`, though compounding `>10%` per-layer L2 errors across 24+ layers requires conservative thresholds (`θ ≤ 0.10–0.20`).

---

### 4. Phase 3: CUDA/Triton Kernel Audit (`kernel_audit.py`)

Informed directly by Phases 1 and 2, `kernel_audit.py` pivots **away** from unstructured text delta-spiking (which loses to 128-byte coalesced warp loads on GPUs) and benchmarks **single-token autoregressive decode (`T = 1`)** using **Packed INT4 Block-64 State + Scale-Decoupled Decay** against `flash-linear-attention` (`fla`'s `fused_recurrent_gated_delta_rule` FP16 baseline) and a 1-pass Triton FP16 kernel (`fla`'s chunked kernels such as `chunk_gated_delta_rule` target multi-token prefill/training sequences rather than `T = 1` decode):

1. Store `S_t` as packed `uint8` nibbles (`2 × INT4` per byte, split cleanly as low block `0..63` / high block `64..127`) + FP32 block scales `Sc` (`3.56×` smaller HBM state than FP16).
2. Execute `Sc *= alpha_t` and on-the-fly nibble dequantization inside registers, repacking nibbles only on active writes (`beta >= 0.05`).
3. Validate numerical parity against the PyTorch reference locally (`python3 kernel_audit.py --dry-run-cpu`) and run CUDA benchmarks via `python3 kernel_audit.py --batches 1 8 32 64`.

#### Measured RTX 4090 Benchmark (`H = 16`, `d_k = d_v = 128`, `PyTorch 2.15 / Triton 3.9`)

Validated against PyTorch INT4 reference (1-step parity at `B = 4, β = 1.0`): **output cosine = `1.00000`**, max scale diff = `3.73e-09`.

| Batch (`B`) | Kernel | Latency (`μs`) | Theoretical State IO (`MB`) | Est. Eff. BW (`GB/s`) | Speedup vs. `fla` / Triton FP16 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | `fla` `fused_recurrent` (FP16) | `11.95` | `1.05` | `87.7` | `1.00×` |
| **1** | Triton Fused FP16 (1-pass) | `5.12` | `1.05` | `204.7` | `2.33×` / `1.00×` |
| **1** | Triton INT4-Blk64 (0% skip, `β = 1.0`) | `4.92` | `0.29` | `60.0` | `2.43×` / `1.04×` |
| **1** | Triton INT4-Blk64 (100% skip, `β = 0.008`) | `4.05` | `0.16` | `40.4` | `2.95×` / `1.26×` |
| **8** | `fla` `fused_recurrent` (FP16) | `21.73` | `8.39` | `386.0` | `1.00×` |
| **8** | Triton Fused FP16 (1-pass) | `12.22` | `8.39` | `686.5` | `1.78×` / `1.00×` |
| **8** | Triton INT4-Blk64 (0% skip, `β = 1.0`) | `7.71` | `2.36` | `306.2` | `2.82×` / `1.58×` |
| **8** | Triton INT4-Blk64 (100% skip, `β = 0.008`) | `6.87` | `1.31` | `190.7` | `3.16×` / `1.78×` |
| **32** | `fla` `fused_recurrent` (FP16) | `60.63` | `33.55` | `553.4` | `1.00×` |
| **32** | Triton Fused FP16 (1-pass) | `39.53` | `33.55` | `848.7` | `1.53×` / `1.00×` |
| **32** | Triton INT4-Blk64 (0% skip, `β = 1.0`) | `16.84` | `9.44` | `560.4` | `3.60×` / `2.35×` |
| **32** | Triton INT4-Blk64 (100% skip, `β = 0.008`) | `12.05` | `5.24` | `435.0` | `5.03×` / `3.28×` |
| **64** | `fla` `fused_recurrent` (FP16) | `115.63` | `67.11` | `580.4` | `1.00×` |
| **64** | Triton Fused FP16 (1-pass) | `78.23` | `67.11` | `857.9` | `1.48×` / `1.00×` |
| **64** | Triton INT4-Blk64 (0% skip, `β = 1.0`) | **`28.54`** | `18.87` | `661.3` | **`4.05×` / `2.74×`** |
| **64** | Triton INT4-Blk64 (100% skip, `β = 0.008`) | **`22.03`** | `10.49` | `475.9` | **`5.25×` / `3.55×`** |

- **Synthetic Bounding Cases (`0%` vs. `100%` Skip Rate):** `active write` (`β = 1.0`) and `gated skip` (`β = 0.008 < 0.05`) use uniform synthetic `β` tensors rather than real-model gate distributions, so `4.05×` and `5.25×` at `B = 64` represent all-write vs. all-skip bounds; real decode speedup scales with the empirical `β < 0.05` skip fraction.
- **Estimated Bandwidth Note:** `Est. Eff. BW` is derived from `triton.testing.do_bench` latency and theoretical state bytes moved (no live hardware PMU counters, as `ncu` returned `ERR_NVGPUCTRPERM`); at `B = 1–8`, L2 cache residency and launch overhead dominate.
- **GPU L2-to-DRAM cliff mirrors Phase 1:** At `B = 1` (`0.52 MB` FP16 state), both FP16 and INT4 reside inside the RTX 4090's `72 MB` L2 cache and kernel launch overhead (`~3–4 μs`) dominates (`5.12 μs` vs. `4.05 μs`). Once state traffic saturates L2 at `B = 32–64` (`33.6–67.1 MB` FP16 IO vs. `9.4–18.9 MB` INT4 active / `5.2–10.5 MB` INT4 gated-skip), **in-register INT4 scale-decoupled decode runs `2.74×–3.55×` faster than 1-pass Triton FP16 and `4.05×–5.25×` faster than `fla`**.

---

## Architectural & Hardware Takeaways

1. **Keep active recurrent states SRAM-resident:** Sizing compiler-managed SRAM scratchpads around persistent `d_k × d_v` states (`4.50–16 MB`) eliminates the off-chip DRAM spill cliff across long horizons (`16K+` tokens) and increases concurrent batch capacity (`~3.5×–4×`) on cache-limited GPUs.
2. **Decouple exponential decay from low-bit integers:** Supporting in-register FP32 block-scale decay (`s_blk ← α_t · s_blk`) with on-the-fly 4-bit nibble dequantization prevents `α_t ≈ 1` contraction from stalling in INT4/FP8 while cutting memory writeback on gated-skip steps.
3. **Match delta-spiking to modality and hardware:** Temporal delta-coding pays off on continuous, highly correlated streams (audio/video/sensors) or custom zero-skipping ASICs—not on GPU text kernels where discrete token jumps limit safe sparsity.

---

## Scope & Honest Caveats

- **Analytical Energy Model (Phase 1):** Models dynamic CMOS data-movement and compute energy (`45nm` Horowitz baseline + `5nm/7nm` CACTI-scaled bands); static SRAM leakage power is not modeled separately. At `B = 1`, streaming static weights (`1.56 GB`) dominates short contexts until KV spill overtakes weights at `L ≥ 4K–16K`.
- **Accuracy vs. State Alignment (Phase 2A):** With `M = 24` pairs in `d_k = 128`, high-dimensional cosine margin allows `100%` top-1 recall even while state norm swells `12×` and cosine drops to `0.49`—highlighting why recurrent quantization must track cosine similarity and `||S_t||_F`, not task accuracy alone.
- **Text Delta-Sparsity Scope (Phase 2B):** Synthetic MQAR only scores terminal query tokens; on real `Qwen2.5-0.5B-Instruct` hidden states, keeping per-layer L2 error low across 24+ sequential layers restricts safe thresholds to `θ ≤ 0.10–0.20` (`~8%–25%` early/mid-layer average).
- **GPU Batch Regime & `fla` Attribution (Phase 3):** Single-user (`B = 1`) single-layer GPU decode already fits inside RTX 4090's `72 MB` L2 cache, so kernel launch overhead masks compression gains until batching saturates L2 (`B = 32–64`). Comparing `fla` → Triton FP16 (`1.48×` at `B = 64`) isolates decode specialization vs. general-purpose kernel support, while Triton FP16 → Triton INT4 (`2.74×–3.55×`) isolates pure 4-bit state compression and gated-skip savings.
- **Hardware Counter Access (Phase 3):** On the Vast.ai container, `ncu --query-metrics` succeeded while live PMU profiling returned `ERR_NVGPUCTRPERM` due to container permissions, so effective `GB/s` is derived from `triton.testing.do_bench` latency and theoretical tensor bytes moved.
