# OPERA-LM: Position as Structure

**Scaling Attention-Free, Tokenizer-Free, Position-Encoding-Free Language Models via Dyadic Fenwick Trees and Associative Fast-Weight Memory**

**OPERA** replaces quadratic self-attention, subword tokenizers, and explicit positional encodings with two complementary position-free sequence mechanisms wired in series per layer (`sheaf_seq`):

1. **Structural Coordinate Skeleton (`Fenwick Spinor Tree` + `Causal Sheaf Coboundary`):** Per-block unconstrained $3\times 3$ linear maps (`rot_free`, `node_product='none'`), content-dependent child fusion gates, `blockrms`, and overflow-safe $\phi(x)=\tanh(x)+0.1x$ compose prefixes bottom-up via Fenwick binary-indexed decomposition at $\mathcal{O}(T \log T)$ total training work and $\mathcal{O}(L \log T)$ per-byte incremental decode cost (`OperaDecoder`), paired with a causal 1D sheaf coboundary $\delta_{\text{cob},t}=W_{\text{cob}}(x_t - p_{t-1})$ to compensate for dyadic boundary shifts. Distinct prefix lengths execute structurally distinct circuits, encoding position strictly as graph topology (**position is structure**).
2. **Operator-Valued Associative Memory (`Rank-32` Householder `Gated DeltaNet` + `Byte Stem`):** A rank-32 selective-erase `Gated DeltaNet` fast-weight memory (`S_t` in SRAM/registers via warp-resident CUDA Triton and Apple Metal kernels, `K=4` causal depthwise conv, Layer-0 `V0-lerp`) preceded by a multi-scale causal gated `3/5`-gram byte stem (`byte_stem_dim`) and stabilized with `Peri-LN`, convex `DenseStream`, `MTP-4`, tail `SWA`, and `Muon`.

**Headline Results (FineWeb-Edu, Same 4 GB Stream, Chinchilla $r = 20$):**
- **`3.53x` training compute win over matched byte Transformers (`58.9 σ` across 3 seeds):** At `56.4M` parameters, `OPERA-Byte` hits **`1.2018` BPB** with **`0` non-finite gradient skips**, beating the earlier `384.8M` parallel unit-quaternion prototype (`OPERA-Quat`, `1.2279` BPB) by `-0.0261` BPB at **`46.6x` less compute**, and leading a matched `RoPE + QK-Norm + FlashAttention-2 + Muon` Byte Transformer (`1.2619` BPB at `59.7M`) by `-0.0601` BPB (`~1.85x` wall-clock speedup; `1.3459 ± 0.0005` vs. `1.4298 ± 0.0013` BPB across 3 seeds at `~15M`).
- **Flat `16,384`-byte (`16x` context) zero-shot extrapolation:** Trained strictly at $T = 1{,}024$ bytes with `pe_mode='none'`, `56.4M` `OPERA-Byte` holds **`1.1318 -> 1.1496` BPB (`1.016x`)** across `1..16,384` bytes, while `59.7M` `RoPE + QK-Norm` degrades to `3.1103` BPB (`2.604x`, **`-1.9607` BPB** gap).
- **BPE parity & `#1` zero-shot HellaSwag (`38.0%` `acc_bpb`):** On identical `16,384`-vocab BPE tokens, `OPERA-BPE` (`1.1839` BPB) beats the iso-compute `RoPE` BPE Transformer (`1.1926` BPB, `1.13x` FLOP efficiency); zero-shot on byte-length-normalized HellaSwag, `56.4M` `OPERA-Byte` ranks `#1` across all byte and BPE baselines (`38.0%`).
- **`7,300x` smaller KV-free decode state & pure-SSM attribution:** `OperaDecoder` uses `0.28 MiB` vs. `2,048 MiB` at `65,536` bytes. Against an iso-parameter pure `Gated DeltaNet` SSM (`OPERA w/o Tree`, `+8-10%` extra heads), the upstream Fenwick Tree + Sheaf Coboundary opens a widening **`-0.0063` BPB (`12.6 σ`) FineWeb / `-0.0139` BPB (`>20 σ`, `1.27x` FLOP) OOD SimpleWiki** advantage by `32M`, with `+1.5558` BPB (`7x` super-additive) structural coupling inside the trained circuit (see [Headline Results](#headline-results-five-family-fineweb-edu-scaling-16k-extrapolation--attribution) and [v11 9k Ablations](#opera-v11-sheaf-sequential-gdelta-and-byte-stem-dec-2026)).

![Five-family compute and parameter scaling on FineWeb-Edu held-out BPB](docs/figures/v11_scaling_5family.png)

![Per-position held-out loss from 1 to 16,384 bytes (16x trained context) on FineWeb-Edu](docs/figures/v11_extrapolation_16k.png)

![One OPERA layer: Spinor Fenwick tree, causal Fenwick readout, causal sheaf coboundary, and Rank-32 Gated DeltaNet memory](docs/figures/arch_overview.png)

```python
import torch
from opera_lm import OperaSpinorFenwickTree, opera_v11_arch_kwargs

# Flagship OPERA-v11 (5.68M params at d=320, L=3): sheaf_seq + P=32 GDelta + byte stem
model = OperaSpinorFenwickTree(
    vocab_size=259, d=320, num_layers=3, **opera_v11_arch_kwargs(320, 3)
)
ids = torch.randint(3, 259, (2, 1024))
lengths = torch.tensor([1024, 700])
logits = model(ids, lengths).logits[-1]  # final-layer logits [2, 1024, 259]
```

Add `use_metal=True` on Apple Silicon or `use_triton=True` on CUDA (with
`OPERA_TRITON_CUSTOM_OP=1` when using `torch.compile`) for the fused
compose, activation, and `GDelta` (`P in {4, 8, 16, 32}`) kernels. The math
is identical (selftested).

The earlier `172M` `OPERA-Quat` (`v8`) chat checkpoint is on the Hub (raw bytes in, raw bytes out, no tokenizer at inference):

```python
from opera_lm.chat import load_model, format_prompt, stream_generate
model, cfg = load_model("TheInvestigator/opera-lm-chat")   # or a local export folder
for text in stream_generate(model, format_prompt([], "Hello! Who are you?")):
    print(text, end="", flush=True)
```

## Install

```bash
pip install -e .            # core (torch, numpy)
pip install -e ".[data]"    # + HuggingFace datasets, for opera_lm.train / load_data
# or without installing the package:
pip install -r requirements.txt
```

Verify the installation by running the shipped self-test suite (equivalence,
causality, fold variants, param budgets, gradient checks):

```bash
python -m opera_lm.selftest     # ends with: ALL PASS
python examples/train_toy.py    # trains on random tokens, no download
```

## Headline Results: Five-Family FineWeb-Edu Scaling, 16k Extrapolation & Attribution

All `19` Chinchilla scaling runs (`r = 20` bytes/parameter, $T = 1{,}024$, `batch = 32`, `bf16`, `0` non-finite gradient skips) share deterministic streaming splits from `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `seed=42`, `926.7` mean non-padded bytes/seq), alongside `4k` out-of-distribution `Simple English Wikipedia` evaluation and `16,384`-byte zero-shot extrapolation.

### 1. Five-Family Compute & Parameter Scaling (`5.5M -> 71.4M`)

| Family | Rung (`d×L`) | Params $N$ | Train Bytes $D$ | Compute $C$ (FLOPs) | FineWeb BPB | SimpleWiki BPB |
|---|---|---:|---:|---:|---:|---:|
| `OPERA-Byte` *(bytes, pe=none)* | `320×3` | `5.68M` | `0.11 GB` | `3.87×10¹⁵` | **`1.5214`** | `1.7896` |
| `OPERA w/o Tree` *(Gated DeltaNet-Byte)* | `320×3` | `5.72M` | `0.11 GB` | `3.93×10¹⁵` | `1.5212` | `1.7838` |
| `Transformer-Byte` *(RoPE+QKNorm)* | `384×3` | `5.52M` | `0.11 GB` | `3.66×10¹⁵` | `1.5840` | N/A |
| `OPERA-Byte` *(bytes, pe=none)* | `512×3` | `14.29M` | `0.29 GB` | `2.45×10¹⁶` | **`1.3761`** | **`1.6151`** |
| `OPERA w/o Tree` *(Gated DeltaNet-Byte)* | `512×3` | `14.37M` | `0.29 GB` | `2.48×10¹⁶` | `1.3810` | `1.6195` |
| `OPERA-Byte` *(depth check, 3-seed)* | **`384×6`** | `15.80M` | `0.32 GB` | `3.00×10¹⁶` | **`1.3459 ± 0.0005`** | `1.5736` |
| `OPERA w/o Tree` *(narrow depth)* | `384×6` | `15.83M` | `0.32 GB` | `3.01×10¹⁶` | `1.3428` | `1.5633` |
| `Transformer-Byte` *(RoPE+QKNorm, 3-seed)* | `640×3` | `15.10M` | `0.30 GB` | `2.74×10¹⁶` | `1.4298 ± 0.0013` | N/A |
| `OPERA-Byte` *(bytes, pe=none)* | `768×3` | `32.01M` | `0.64 GB` | `1.23×10¹⁷` | **`1.2703`** | **`1.4871`** |
| `OPERA w/o Tree` *(Gated DeltaNet-Byte)* | `768×3` | `32.07M` | `0.64 GB` | `1.23×10¹⁷` | `1.2766` | `1.5010` |
| `Transformer-Byte` *(RoPE+QKNorm)* | `960×3` | `33.71M` | `0.67 GB` | `1.36×10¹⁷` | `1.3257` | N/A |
| **`OPERA-Byte` *(bytes, pe=none)*** | **`1024×3`** | **`56.42M`** | **`1.13 GB`** | **`3.82×10¹⁷`** | **`1.2018`** | **`1.4188`** |
| `Transformer-Byte` *(RoPE+QKNorm)* | `1280×3` | `59.70M` | `1.19 GB` | `4.28×10¹⁷` | `1.2619` | N/A |
| *Prior prototype: `OPERA-Quat` (`v8`)* | `4608×2` | `384.8M` | `7.70 GB` | `1.78×10¹⁹` | `1.2279` | N/A |
| **`OPERA-BPE` *(BPE 16k, pe=none)*** | **`512×3`** | **`31.30M`** | **`0.63 GB`** | **`1.18×10¹⁷`** | **`1.1839`** | N/A |
| `Transformer-BPE` *(BPE 16k, RoPE)* | `256×3..1024×3` | `10.8M..71.4M` | `0.22..1.43 GB` | `1.40e16..6.10e17` | `1.3667..1.0950` | N/A |

- **Power-law fits (`L=3`):** `OPERA-Byte` follows $\mathrm{BPB} = 0.590 + 24.65\,C^{-0.0913}$ ($\mathrm{rmse}=0.0008$) vs. `Transformer-Byte` at $0.679 + 25.02\,C^{-0.0926}$ ($\mathrm{rmse}=0.0006$), giving a **`3.53x` compute efficiency** (`~1.85x` real wall-clock convergence speedup accounting for kernel time).
- **3-seed separation at `~15M` (`seeds {42, 43, 44}`):** `OPERA-Byte` (`384×6`: `1.3456, 1.3465, 1.3457` -> `1.3459 ± 0.0005`) beats `Transformer-Byte` (`640×3`: `1.4309, 1.4283, 1.4301` -> `1.4298 ± 0.0013`) by **`-0.0839` BPB (`58.9 σ`)**.
- **BPE parity (`OPERA-BPE`):** On identical `16k`-vocab BPE tokens ($T = 1{,}024$), `OPERA-BPE` (`1.1839` BPB) beats the `Transformer-BPE` iso-FLOP fit (`1.1926` BPB) by `-0.0087` BPB (`1.13x` compute efficiency).

### 2. `16,384`-Byte (`16x` Context) Zero-Shot Extrapolation & Zero-Shot Downstream Accuracy

Evaluated position-by-position on `128` held-out FineWeb-Edu documents (`16,384` bytes each) after training strictly at $T = 1{,}024$:

| Context Band (Bytes) | Ratio | `56.4M` `OPERA-Byte` (`pe=none`) | `59.7M` `Transformer-Byte` (`RoPE+QKNorm`) | `OPERA` Advantage |
|---|---:|---:|---:|---:|
| `1 - 1,024` *(in-length)* | `1x` | **`1.1318`** (`1.000x`) | `1.1945` (`1.000x`) | `-0.0627` |
| `1,025 - 2,048` | `2x` | **`1.1122`** (`0.983x`) | `1.1900` (`0.996x`) | `-0.0778` |
| `2,049 - 4,096` | `4x` | **`1.1250`** (`0.994x`) | `1.2779` (`1.070x`) | `-0.1529` |
| `4,097 - 8,192` | `8x` | **`1.1437`** (`1.010x`) | `1.9304` (`1.616x`) | **`-0.7867`** |
| **`8,193 - 16,384`** | **`16x`** | **`1.1496`** (`1.016x`) | **`3.1103`** (`2.604x`) | **`-1.9607` BPB** |

Zero-shot byte-length-normalized accuracy (`acc_bpb` / `acc_raw`, `n = 1,000` items per task via `experiments/eval_downstream_bytes.py`):

| Model (`~31M-71M`, `r = 20`) | Mode | Params | HellaSwag (`bpb`/`raw`) | ARC-Easy (`bpb`/`raw`) | ARC-Chal (`bpb`/`raw`) | WinoGrande (`bpb`/`raw`) |
|---|---|---:|---:|---:|---:|---:|
| **`OPERA-Byte` (`1024×3`)** | **Bytes** | `56.4M` | **`38.0%`** / **`32.8%`** | `37.0%` / `38.8%` | `19.6%` / `17.8%` | `49.6%` / `51.8%` |
| `Transformer-Byte` (`RoPE`, `1280×3`) | Bytes | `59.7M` | `37.3%` / `31.7%` | `36.1%` / `36.4%` | `21.3%` / `16.5%` | `51.0%` / `51.7%` |
| `OPERA-BPE` (`512×3`) | BPE | `31.3M` | `35.7%` / `31.9%` | `39.4%` / `40.8%` | `20.2%` / `17.0%` | `49.4%` / `50.3%` |
| `Transformer-BPE` (`RoPE`, `1024×3`) | BPE | `71.4M` | `35.7%` / `32.7%` | **`42.4%`** / **`45.1%`** | `21.5%` / `17.0%` | **`51.2%`** / **`52.3%`** |

### 3. Pure-SSM Attribution (`OPERA w/o Tree`) & `OperaDecoder` State Footprint

- **Tree vs. Pure-SSM (`Gated DeltaNet-Byte`, `<=0.73%` param diff):** At `d = 320`, both families tie (`1.5214` vs. `1.5212`); once width reaches $d \ge 512$–$768$, placing the Fenwick Spinor Tree + Sheaf Coboundary upstream of `Gated DeltaNet` pulls ahead monotonically: **`-0.0049` BPB (`~10 σ`)** at `512×3`, widening to **`-0.0063` BPB (`~12.6 σ`)** on FineWeb and **`-0.0139` BPB (`>20 σ`, `1.27x` compute)** out-of-distribution on SimpleWiki at `768×3` (`32M`).
- **11-way surgical circuit knockout (`5.68M` checkpoint):** Zeroing `Gated DeltaNet` adds `+2.6619` BPB (`~90%` of the `1k` gain over attention), while zeroing the Fenwick Spinor Tree prefix across both $W_{\text{mix}}p_t$ and $(x_t - p_{t-1})$ causes **`+1.5558` BPB** damage (exceeding `SwiGLU` at `+1.1622`, `Byte Stem` at `+0.3811`, and `4-Tap Conv` at `+0.2913`) because fast-weight keys and values anchor directly onto the differential Fenwick coordinate frame.
- **Reproduce all scaling runs, `16k` probes, and downstream evals:** [`colab/OPERA_v11_Scale.ipynb`](colab/OPERA_v11_Scale.ipynb), [`colab/OPERA_v11_Paper_Completion.ipynb`](colab/OPERA_v11_Paper_Completion.ipynb), and [`experiments/ladder.py`](experiments/ladder.py).

![Incremental decode cache memory and per-token latency up to 65,536 bytes on NVIDIA L4](docs/figures/bench_decode_d2048_L4.png)

## What's in the package

- **`opera_lm.model`**: `OperaSpinorFenwickTree`, `opera_v11_arch_kwargs`
  (canonical proportional `OPERA` / `OPERA-BPE` / `OPERA w/o Tree` configs),
  plus the functional helpers (`fenwick_blocks`, quaternion ops,
  `geometric_product`, `associative_scan`, `count_params`).
- **`opera_lm.incremental`**: `OperaDecoder` for Fenwick-incremental
  decoding at O(L log T) compose nodes per token (vs. O(L T log T) for a
  full re-forward; `0.28 MiB` state vs. `2,048 MiB` KV cache at `T=65,536`).
  Supports both legacy folds and full `OPERA` (`sheaf_seq`, `GDelta` `P=32`,
  `byte_stem_dim`, `DenseStream`, `V0-lerp`, `Peri-LN`). Exact vs. the full
  forward (selftested, atol 1e-5); `fold_mode='left'` only.
- **`opera_lm.muon`**: `Muon` (Newton-Schulz orthogonalized momentum,
  batched per 3×3 map for `rot_free`) + `split_muon_params` (including
  exclusions for conv taps, norms, and decay logits).
- **`opera_lm.losses`**: `lm_loss`, `train_lm_loss` (with unbiased
  auxiliary-position subsampling and optional `mtp_k` multi-token
  prediction), `msup_loss`.
- **`opera_lm.train`**: the full research training loop (`train()`),
  with GPU-resident data, exact batch-stream checkpoint resume, tail SWA
  (`swa_frac`), `mtp_k` heads, bucketed length-extrapolation evaluation, and
  `DenseStream` / RMT spectral diagnostics.
- **`opera_lm.data`**: the Wikipedia loaders (`load_data`), needs the
  `[data]` extra.
- **`opera_lm.metal_kernel`**: optional fused Metal (Apple Silicon)
  kernels for the compose node; used only when `use_metal=True`.
- **`opera_lm.triton_kernel`**: fused CUDA Triton kernels for the compose
  node (`fused_node_triton`), overflow-safe activation (`fused_act_triton`),
  and selective-erase `Gated Delta-Rule` (`gdelta_triton`, `P in {4, 8, 16,
  32}`, chunked-16 checkpointed backward), with `torch.library.custom_op`
  wrappers under `OPERA_TRITON_CUSTOM_OP=1` for `torch.compile` safety;
  `python -m opera_lm.triton_kernel --test` checks them against reference.
- **`opera_lm.hmem_kernel`**: row-parallel SIMD Metal kernels (`mps`) and
  Triton dispatch (`cuda`) for selective-erase `GDelta` (`gdelta_core`,
  `gdelta_qk_core`, `gdelta_qkv_core`), fused Metal quaternion Hebbian
  memory (`hmem_core`), and causal short depthwise convolution
  (`causal_dwconv`). PyTorch reference path everywhere else.
- **`opera_lm.packed`**: memory-mapped sequence pools
  (`PackedBatchSource`) for corpora too large to hold in RAM, with exact
  batch-stream resume.
- **`opera_lm.reprs`**: byte / BPE corpus builders and the BPB
  conversion.

## Configuration reference

Every arm is a constructor flag on `OperaSpinorFenwickTree`. Flags left at
defaults reproduce the validated incumbent (the paper's `--fold left`
model) exactly.

### Core

| parameter | default | meaning |
|---|---|---|
| `vocab_size` | N/A | vocabulary size |
| `d`, `nb` | 768, 192 | state width; must satisfy `d = 4·nb` (nb spinor blocks of scalar+3-vector) |
| `num_layers` | 2 | tree+fold layers; each layer's prefix states get LM-head supervision |
| `pe_mode` | `'sin'` | `'none'` = position-is-structure (the paper configuration), `'sin'`, `'rotor'` |
| `rot_mode` | `'so3'` | per-block maps: `'so3'` (quaternion-parameterized rotations) or `'free'` (unconstrained 3×3; the paper's default after the pre-registered ablation) |
| `tie` | `False` | tie embedding and head (with the logit-scale init fix) |
| `dropout` | `0.0` | dropout on embeddings and cross-layer MLP |

### Fold variants (`fold_mode`): how each prefix's Fenwick blocks compose

*(For the full mechanism guide covering the state space, the compose node, and
every fold including the OAM fold, see
[`docs/OPERA_Mechanisms_Guide.md`](docs/OPERA_Mechanisms_Guide.md).)*

| fold | idea | extra flags | status in the research record |
|---|---|---|---|
| `'left'` (default) | sequential gated fold, largest block first | `fold_rotors='separate'`, `fold_scale` | the incumbent; all headline results |
| `'rack'` | each block *conjugates* the accumulator by its unit spinor (exact isometry) + gated injection | `rack_exitnorm=True` (one LayerNorm at the fold exit: the r18 variant) | isometry verified; slower convergence at fixed budget |
| `'spine'` | attention over the fold's running accumulators (the tree-native snapshot cache) | N/A | **retired** (uses attention; null at toy rung, 5th readout null; kept only for the record) |
| `'attend'` | one attention round over each position's own <= log T blocks, then one compose | N/A | **retired** (uses attention; kept only for the record as it reverse-falsified the bottleneck theory) |
| `'revolving'` | fixed-depth gated fold, one gate per stage | `tree_drop` | ablation arm |
| `'balanced'` | pairwise reduction over the blocks | N/A | ablation arm |
| `'oam'` | k charged isometric channels twisted at injection | `oam_k`, `oam_charges`, `oam_phi`, `oam_shared_gate`, `oam_combine`, `oam_pair`, `oam_transport`, `oam_levelgate`, `oam_chan_emb` | charge line closed (null at maximum dose) |
| `'scan'` | replaces tree+fold with an associative scan over quaternion semidirect pairs (the SSM-style sibling) | `scan_salience`, `scan_decay_bias`, `workspace` | quality parity with left at 0.57× dispatches |

```python
# The r18 isometric fold: geometry inside, one norm at the boundary
model = OperaSpinorFenwickTree(vocab_size=10000, d=640, nb=160, num_layers=4,
                               pe_mode='none', fold_mode='rack',
                               rack_exitnorm=True, rot_mode='free')
```

### Holographic memory (in-context recall, attention-free)

Full design, derivation and results:
[`docs/OPERA_Recall_Research_2026-09-24.md`](docs/OPERA_Recall_Research_2026-09-24.md).

| parameter | default | meaning |
|---|---|---|
| `hmem_nb` | `0` | `n>0`: memory heads/slots per layer (`round(37*d/320)` in `v11`; `d/4` in `v8`) |
| `hmem_rule` | `'hebbian'` | `'gdelta'` (rank-$P$ selective-erase Gated Delta-Rule, used in `OPERA-v10/v11`), `'gdelta_qk'`, `'gdelta_qkv'`, or `'hebbian'` (quaternion binding, used in `v8`) |
| `hmem_delta_p` | `4` | state rank $P$ per head in `'gdelta'` (`P=32` in `OPERA-v10/v11`; Metal & Triton support `P in {4, 8, 16, 32}`) |
| `hmem_decay` | `'none'` | `'gated'` (data-dependent forget gate, recommended: fixes long-range droop and preserves intra-word morphological resets), `'log_gated'` (Mamba-2 exponential decay, falsified on bytes), or `'fixed'` |
| `hmem_conv` | `0` | `K>0`: causal depthwise short conv over Q/K/V (`hmem_conv=4` in `v10/v11`) |
| `block_mode` | `'coupled'` | `'sheaf_seq'` (`OPERA-v10/v11`: Fenwick + causal sheaf coboundary frame $\to$ sequential `GDelta` fiber $\to$ `Peri-LN SwiGLU`), `'clean_split'`, or `'coupled'` |
| `byte_stem_dim` | `0` | `>0` (`112` at `d=320` in `v11`): multi-scale causal gated `3/5`-gram byte-ngram stem (`RMSNorm -> SiLU(DWConv_3(u)) * DWConv_5(v) -> PeriStemNorm`) lifting `L0` embedding rank |
| `peri_ln` / `dense_stream` | `False` | `Peri-LN` residual branch normalization (`(n_res*L)^-0.5` init) and `'convex'` softmax layer-skip fusion across layers (`OPERA-v10/v11`) |
| `hmem_v0_lerp` | `False` | low-rank value residual interpolation from Layer 0 (`hmem_v0_rank >= 32`) |
| `ffn_type` / `ffn_dim` | `'gelu', 0` | `'swiglu'` with `ffn_dim=d` (`OPERA-v10/v11`) |
| `trim_fusion_gate` | `False` | 2-channel linear fold fusion gate (`node_product='none'`, `stream_conv=4`) |

Training-side flagship additions in `train()`: `mtp_k=4` (`mtp_weight=0.3`),
tail stochastic weight averaging (`swa_frac=0.20, swa_every=25`), and
`aux_weight=0.0` (final-layer head only). Use
`opera_v11_arch_kwargs(d, num_layers, token_mode=False)` to instantiate any
width proportionally.

Memory + `sheaf_seq` overhead after Metal/Triton fusion stays `~1.0–1.24×`
the base compose step across `d=320..1024`.

### v9 training arms: train the tree as a tree

```python
from opera_lm import OperaSpinorFenwickTree, lm_loss, msup_loss, curriculum_len

# A. Chrono fold init: fold transport starts near pass-through
#    (accumulator +2.0, new block 0.0, geometric product -2.0); learnable.
model = OperaSpinorFenwickTree(..., fold_mode='left',
                               fold_gate_bias=(2.0, 0.0, -2.0))

# B. Multi-scale node supervision: every internal tree node predicts the
#    first token AFTER its span. Adds no parameters (shares the head).
#    The arm that won the toy rung (-9.87 PPL).
out = model(ids, lengths, return_levels=True)
loss, _, _ = lm_loss(out.logits, ids, lengths)
loss = loss + 0.1 * msup_loss(model, out.levels, ids, lengths)

# C. Length curriculum: T0 tokens, doubling every `every` steps, capped.
#    Deterministic in step (exact resume); eval stays full-length.
T = curriculum_len(step, cur0=64, every=2000, max_len=1024)
ids, lengths = ids[:, :T], lengths.clamp(max=T)
```

### Geometry and optimization knobs

| parameter | default | meaning |
|---|---|---|
| `norm_mode` | `'layer'` | node normalization: `'layer'`, `'rms'` (geometry-preserving global RMS + per-block gains), `'blockrms'` (SO(3)-equivariant per-block RMS) |
| `act_mode` | `'tanh'` | node activation: `'tanh'` (tanh+0.1x) or `'linear'` (equivariance-clean node) |
| `node_residual` | `False` | gated residual across the compose node |
| `lock_mode` | `'none'` | `'interference'` modulates fusion gates by children's geometric alignment (diagnostic lineage) |
| `tree_drop` | `0.0` | randomly force fold gates to identity during training (revolving fold) |
| `grad_checkpoint` | `''` | `'level'` (recompute tree nodes) or `'layer'` (whole layers) for activation memory |
| `use_metal` | `False` | fused Metal compose kernel on Apple Silicon (works with `rot_mode='free'` too); ~2× faster training steps, same model (selftested) |
| `use_triton` | `False` | fused Triton compose, activation, and warp-resident `gdelta_triton` (`P in {4, 8, 16, 32}`) kernels on CUDA (`<= 1.4e-5` compiled grad parity on A100 and L4; `23.3 TFLOP/s` end-to-end on A100) |
| `fold_impl` | `'compact'` | `'downsweep'`: the same left fold for every prefix, computed top-down over the tree so prefixes share their composes (~T per layer instead of ~(T/2) log T; `fold_mode='left'` only; equal up to float reassociation) |

### Stream, tree-width and optimizer knobs (exploratory; `docs/OPERA_Literature_Scan_2026-09-24.md`)

| parameter | default | meaning |
|---|---|---|
| `head_mode` | `'fold'` | `'stream'`: the head reads `LN(current)` after each layer's update. With `'fold'` the last layer's `cross_mlp`/`blend_gate` receive no gradient (34% of a d512/L2 model) |
| `resid_mode` | `'blend'` | `'add'`: additive pre-norm residual instead of the convex scalar blend (needs `head_mode='stream'`) |
| `fold_gate` | `'shared'` | `'separate'`: the left fold gets its own fusion gate, copy-initialized (bitwise incumbent at init) |
| `fold_h0` | `False` | every prefix folds from a learned per-layer start state (no raw-tree-node readouts) |
| `state_mult` | `1` | tree/fold width = `state_mult·d` behind per-layer in/out projections (left fold) |
| `state_tie` | `False` | with `state_mult=k`: the k copies of each slot share its gates and rotors (state grows k×, gate output width unchanged) |
| `node_mix_rank` | `0` | `r>0`: identity-initialized rank-r cross-slot value mixing inside the compose node (bitwise incumbent at init) |
| `aux_weight` (in `train()`) | `0.5` | loss weight of each non-final layer's head |
| `samuon_gamma` (in `train()`) | `1.0` | SAMuon-lite tail boost on Muon's update (arXiv 2608.25990); `1.0` is plain Muon, byte-identical; cosine warmup over `samuon_warmup_frac` (0.3) of training |
| `node_product` | `'quat'` | compose node's third bilinear term: `'quat'` (Hamilton product), `'none'` (two gated linear child paths only; beat `'quat'` in 3-seed d512 ablation), or `'hadamard'` (elementwise control) |
| `product_scale` | `'none'` | `'balanced'` rescales the geometric product gate by geometric-mean child norm (documented null) |
| `hmem_key_norm` | `'slot'` | `'slot'` (per-quaternion unit norm) or `'global'` (normalize across all slots; documented null) |
| `stream_conv` | `0` | `K>0`: causal depthwise conv (`K` taps, zero-init) over each layer's stream input (active `stream_conv=4` in `OPERA-v11`: `+0.2913` BPB knockout contribution when paired with `sheaf_seq` + `GDelta`) |
| `ctx_trace` | `()` | tuple of fixed half-lives (tokens) for zero-init per-channel running-mean context traces (documented null) |
| `frame_mode` | `'none'` | `'linear'` or `'block'`: change-of-frame unit rotor from the previous layer's update (documented null) |
| `aux_anneal_frac` (in `train()`) | `0.0` | fraction of steps to linearly anneal non-final layers' `aux_weight` to 0 (improves L=4 parity with L=2) |
| `matrix_opt` (in `train()`) | `'muon'` | `'muon'` or `'soap'` (Vyas et al. 2024; faster at 3k steps, ties Muon by 9k) |
| `rot_opt` (in `train()`) | `'matrix'` | `'matrix'` (uses `matrix_opt`), `'adamw'`, or `'rotor'` for `rot_free`'s 3×3 maps (documented null) |

### The full research pipeline

`opera_lm.train.train()` is the exact loop the results were produced with:
GPU-resident data, AMP, torch.compile, checkpoint/resume with exact batch
streams, bucketed extrapolation eval, and the RMT spectral diagnostic:

```python
from opera_lm.train import train

train(steps=20000, batch=16, max_len=256, vocab_size=10000,
      d=640, nb=160, num_layers=4, eval_max_len=2048,
      device='cuda', pe_mode='none', fold_mode='left', rot_mode='free',
      data_mode='docs',          # 'sentences' | 'docs' | 'docs-en'
      msup=True, msup_weight=0.1,                 # arm B
      fold_gate_bias=(2.0, 0.0, -2.0),            # arm A
      curriculum=(64, 2000),                      # arm C
      optimizer='muon', muon_lr=0.02,             # T0.1: Muon on matrix
                                                  # params (rot_free's
                                                  # per-block 3x3 maps,
                                                  # cross_mlp, head),
                                                  # AdamW on the rest
      seed=42, out_dir='runs')
```

`train()` also accepts `data=(train, test_short, test_long, vocab_size)`
(pre-tokenized sequences, bypassing `load_data`) and `idx2word`, which is
the entry point for custom tokenizers/corpora (see `opera-chat/`).
`opera_lm.Muon` / `split_muon_params` are exported for standalone use,
and `opera_lm.OperaDecoder` gives O(log T)-per-token incremental
decoding for `fold_mode='left'` models (exact vs full forward,
selftested).

### Recommended starting points

- **OPERA-v11 (current flagship, byte-level):** use the quickstart above with
  `opera_v11_arch_kwargs(d, num_layers)` (`sheaf_seq`, `P=32` `GDelta`,
  `hmem_conv=4`, `stream_conv=4`, `Peri-LN` `SwiGLU`, `DenseStream('convex')`,
  `V0-lerp`, `byte_stem_dim`), trained with `Muon` + `MTP-4` + `SWA` (`aux_weight=0.0`)
- **OPERA-v8 ladder line (`5M–385M` FineWeb-Edu):**
  `vocab_size=259, pe_mode='none', fold_mode='left', rot_mode='free',
  head_mode='stream', fold_impl='downsweep', hmem_nb=d/4,
  hmem_decay='gated'`, trained with Muon (`optimizer='muon',
  muon_lr=0.02, muon_include='fusion_gate', muon_wd=0.01`)
- **The Original model:** `pe_mode='none', fold_mode='left', rot_mode='free'`
- **The v9 stack (toy-validated):** the above + `msup=True` +
  `curriculum=(64, 250)` at toy scale
- **To experiment:** every arm above composes by constructor flag; the
  self-test suite (`python -m opera_lm.selftest`) anchors equivalence,
  causality, and param budgets for all of them, so extend it when you add
  your own.

## OPERA-v11: Sheaf-Sequential `GDelta` and Byte Stem (Dec 2026)

Controlled `9,000`-step Chinchilla showdown (`batch=8`, `T=1,024`, `73.7M`
unpadded bytes from `assets/packed_bytes_T1024_all`, `seed=42`, `nan_skips=0`,
~`5.68M` params) against the matched `RoPE + QK-Norm + Muon` byte
Transformer, Stage-0 `OPERA` (`gd_p8_h200`), and pure `Gated DeltaNet`
(`tree_mode='off'`):

| Arm (`9,000` steps) | Configuration (`~5.7M` params) | In-Length BPB (`<=1024`) | `4k` OOD `1–1024` | `4k` OOD `1025–2048` | `4k` OOD `2049–4096` (`4k/1k`) |
|---|---|---|---|---|---|
| **`v11c_bytestem_only_p32_pool_9k`** | **`OPERA-v11` (`sheaf_seq` + `P=32` `GDelta` + Byte Stem, `pe=none`)** | **`1.3698`** | **`0.8279`** | **`0.7900`** (`0.954×`) | **`0.7729`** (`0.934×`) |
| `v10_sheaf_seq_p32_pool_9k` | `OPERA-v10` (`sheaf_seq` + `P=32` `GDelta`, no byte stem) | `1.3738` | `0.8295` | `0.7933` (`0.956×`) | `0.7748` (`0.934×`) |
| `tf_rope_5m_best_pool_9k` | Byte Transformer (`RoPE + QK-Norm + Muon`, `L=4`) | `1.4296` | `0.8611` | `0.8431` (`0.979×`) | `0.9386` (`1.090×`) |
| `gd_p8_h200_pool_9k` | Stage-0 `OPERA` (`hebbian` / `gdelta` `P=8`, `L=2`) | `1.4367` | `0.8681` | `0.8375` (`0.965×`) | `0.8166` (`0.941×`) |

- **`OPERA-v11` wins both in-length and `4k` OOD:** **`−0.0598 BPB`** ahead
  of `RoPE + QK-Norm + Muon` on held-out in-length bytes (`1.3698` vs
  `1.4296`), and **`−0.1657 BPB`** ahead at `4×` trained context (`0.7729` vs
  `0.9386`, improving monotonically as context grows).
- **Held-out regime probe (`test_long[:24]`):** `v11c_bytestem_only_p32_pool_9k`
  beats `RoPE + QK-Norm + Muon` across every slice (`total 1.5192 vs 1.5919`;
  `rep<=32: 1.5489 vs 1.6403`; `rep33..256: 1.2605 vs 1.3027`;
  `rep257..1024: 1.4557 vs 1.5190`; `novel: 1.5871 vs 1.6674`;
  `WordStart: 3.7242 vs 3.8388`; `MidWord: 1.1475 vs 1.2096`;
  `SpacePunct: 0.8578 vs 0.9289`).
- **Step-by-step `3k` `v11` ablations (`1.5130` `v10` base):**
  `v11a` (`+ PeriCobNorm`) `1.5122 BPB` (`−0.0008`, balanced coboundary
  variance share `83% → 60%`); `v11b` (`+ hmem_decay='log_gated'`) `1.5204 BPB`
  (`+0.0074`, **falsified**, because blocking space resets collapses `L0` key rank);
  `v11c` (`+ byte_stem_dim=112, H=37`) **`1.5066 BPB`** (`−0.0064`, lifts
  post-stem `L0` subspace PR `15.2 → 18.9` and key PR `4.20 → 5.25` at `9k`).

**Reproduce `v11` locally** (`--device mps` or `--device cuda`) **or run the
multi-rung CUDA ladder in [`colab/OPERA_v11_Scale.ipynb`](colab/OPERA_v11_Scale.ipynb):**

```bash
python experiments/repr_study.py --arms v11c_bytestem_only_p32_pool_9k \
    --steps 9000 --batch 8 --packed assets/packed_bytes_T1024_all \
    --test-pkl assets/packed_bytes_T1024_all.test.pkl --save-every 1000 --resume
```

**Honesty box.** The controlled `v10`/`v11` showdown above is single-seed at
`~5.68M` params on the SimpleWiki packed byte pool (`73.7M` bytes). The full
multi-rung `5.5M -> 71.4M` FineWeb-Edu 5-family scaling study, `3`-seed replication
(`58.9 σ`), `16k` extrapolation, and pure-SSM attribution are reported in the
[Headline Results](#headline-results-five-family-fineweb-edu-scaling-16k-extrapolation--attribution) section above (`colab/OPERA_v11_Scale.ipynb` and `colab/OPERA_v11_Paper_Completion.ipynb`).

## Current results (byte-level, Simple English Wikipedia)

Raw UTF-8 bytes (no tokenizer), 1,024-byte training context, bits per
byte (BPB, lower is better). Full record, including the null results:
[`docs/OPERA_Recall_Research_2026-09-24.md`](docs/OPERA_Recall_Research_2026-09-24.md).

**Recall (MQAR).** N key→value pairs, each re-queried later in a 256-token
sequence; accuracy at the query positions. d256, 2 layers.

| model | N=4 | N=8 | N=16 | N=32 |
|---|---|---|---|---|
| OPERA, fold only | 0.002 | 0.003 | 0.002 | 0.002 |
| **+ holographic memory, 256 slots** | **1.000** | **1.000** | **1.000** | **0.973** |
| + holographic memory, 64 slots | 0.998 | 0.988 | 0.789 | 0.399 |

- Without the memory, OPERA is at chance (1/512) even a few tokens back.
  A local-copy control on the same pipeline reaches 100%, so the
  failure is specific to key→value binding.
- With the memory, recall is flat across distance.
- Capacity follows holographic-memory theory: fewer slots, more
  interference.

**Language modeling.** 12,000 steps × 8,192 bytes per step. Two test
sets:
- **a20k:** the original test set, from the first 20,000 articles.
- **full:** a seeded sample from every test article in the corpus.

| model | params | trained on | BPB a20k | BPB full |
|---|---|---|---|---|
| OPERA, no memory | 3.3M | 20k-article slice | 1.8179 | 1.9309 |
| + gated memory | 5.0M | 20k-article slice | 1.7043 | 1.8389 |
| + gated memory | 5.0M | full corpus (217M bytes) | 1.7799 | 1.6203 |
| **+ gated memory, d768** | **11.0M** | full corpus | **1.6572** | **1.4918** |

- **Memory:** −6.2% BPB at equal training (a20k). The gain grows with
  position in the document, from −1.8% on bytes 0–16 to −6.4% past
  byte 512. That pattern means better use of context, not seed noise.
- **Width at fixed data:** −6.9% to −11% BPB on every test set.
- **Length:** at 2× the training length (1,025–2,048 bytes) the loss
  does not rise (PPL 0.99× in-length for the d768 model), with no
  positional encoding.
- **More data:** the full-corpus model is worse on the a20k test set but
  much better on the full one, because the first 20,000 articles are
  longer and unrepresentative. Both are reported for that reason.

**Honesty box.**
1. **Scale is small** (≤11M params, one corpus). The scale runs are
   single-seed; memory models vary ~3% BPB across seeds, so effects
   under ~3% need more seeds.
2. **No transformer baseline in this line, by design** (no attention);
   comparisons are within OPERA.
3. **Held-out text only:** test articles never enter training. About 4%
   of the full test set is templated stubs or tables, which flatters the
   full-corpus model a little.

**Reproduce** (Apple Silicon; add `--device cuda` elsewhere):

```bash
python experiments/mqar.py --hmem-nb 256 --tag hmem256          # recall
python experiments/build_reprs.py --max-articles 20000 --modes bytes
python experiments/build_packed.py                              # full-corpus pool + test set
python experiments/repr_study.py --arms b2m_hmem128_gated_long --steps 12000
python experiments/repr_study.py --arms w768_hmem192_gated_full --steps 12000 \
    --packed assets/packed_bytes_T1024_all
python experiments/eval_pool.py --arms w768_hmem192_gated_full  # every test set
```

## Results at scale: `OPERA-Quat` (`v8`) FineWeb-Edu bytes, 5M to 385M (2026-10 / 2026-11)

`colab/OPERA_Scale.ipynb` and `colab/OPERA_MAX.ipynb` run a compute-optimal
ladder on FineWeb-Edu bytes on a single Colab A100: GPU correctness checks,
data build, throughput benchmark, resumable training, and the fit. Every
rung uses the same code, recipe family, and seed discipline as the
small-scale line. Held-out bits per byte; SimpleWiki is the cross-domain
pool (no in-family tuning):

| rung | params | bytes | C (FLOPs) | FineWeb BPB | SimpleWiki BPB |
|---|---|---|---|---|---|
| d512×L2 | 5.0M | 0.10G | 3.0e15 | 1.7258 | 2.2271 |
| d768×L2 | 11.0M | 0.22G | 1.5e16 | 1.5919 | 2.0425 |
| d1024×L2 | 19.4M | 0.39G | 4.5e16 | 1.5134 | 1.9524 |
| d1024×L4 | 37.3M | 0.75G | 1.7e17 | 1.4624 | 1.8124 |
| d1536×L2 | 43.3M | 0.87G | 2.3e17 | 1.4299 | 1.8129 |
| d2048×L2 | 76.6M | 1.53G | 7.1e17 | 1.3706 | 1.7421 |
| d3072×L2 (r28) | 171.6M | 4.80G | 4.9e18 | 1.2728 | 1.6054 |
| d4608×L2 (flagship) | 384.8M | 7.70G | 1.78e19 | 1.2279* | N/A |

*\*1.2279 on the ladder's held-out set (1.2174 on its own 10 GB pool's held-out set); 86,497 steps, 0 non-finite skips on the fixed overflow-safe tanh kernel.*

Fit over the five `r20` L=2 rungs (5M–77M): **BPB = 1.084 + 118·C^−0.146**
(rmse 0.0025). Both out-of-fit tests (172M at 28 bytes/param and the 385M
flagship `d4608×L2`, 25× the largest fitted compute) land below the
5-rung curve (385M: `1.2279` vs `1.2644` predicted, −2.9%); refitting across
all six `r20` width rungs gives **BPB = 0.879 + 30.6·C^−0.1008** (rmse
0.0051).

Length generalization holds up the scale on identical 4,096-byte held-out
documents: per-position BPB stays within 1% of its 1–1024 in-length value at
2× context (`0.990×` at 19M, `1.008×` at 77M, `0.994×` at 172M) and rises
1–13% at 4× (`1.007×`, `1.126×`, `1.018×`), with no positional encoding
anywhere.

**The chat model.** Fine-tuning the 172M rung for one hour on
smol-smoltalk (as bytes) produces a correctly formatted conversational
model with role markers, turn-taking, and clean stops, served by the
Fenwick-incremental decoder. Model:
`https://huggingface.co/TheInvestigator/opera-lm-chat` · demo Space:
`https://huggingface.co/spaces/TheInvestigator/opera-lm-chat-demo`.
Expect fluent-looking replies, not reliable facts; it is a 172M
byte-level model that has seen ~5 GB of text.

**Honesty box.**
1. Single seed per rung, per house convention; the small-scale seed
   band is ~3% BPB.
2. **Completed baselines:** (a) the OPERA-recipe NoPE+QK-norm byte
   transformer loses to OPERA at every comparable rung (`1.9743` vs `1.5134`
   at d1024) and diverges past d1024 (`+25–30%` at 2× and `+69–77%` at 4×);
   (b) a standard-recipe byte transformer (`RoPE + QK-norm + AdamW`,
   tested at d1024, 25.7M params) trains cleanly (0 skips) to **1.4367 BPB**
   ahead of OPERA 19M (`1.5134`) and OPERA's matched-compute law (~`1.482`),
   with position ratios `0.998×` at 2× and `1.059×` at 4× (vs OPERA 19M's
   `0.990×` and `1.007×`); (c) the tokenized `BPE + RoPE` reference leads
   OPERA by ≈0.2–0.25 BPB at matched compute. Full multi-rung AdamW byte
   and MambaByte ladders remain to be run (`colab/OPERA_Baselines.ipynb`).
3. **Decayed rotations on CUDA (`rot_free`):** under the pre-fix
   `autograd.Function` Triton wrapper, `torch.compile` produced zero
   gradients for `rot_free`, and Muon's decoupled weight decay (`0.01`)
   decayed the 3×3 maps exponentially toward zero (`|R|_F` from `1.75` at
   init to `0.0095` at 77M, `0.0031` at 172M, and `0.0000` at 385M),
   silencing the compose node's vector channels on the largest rungs
   (`docs/OPERA_Recall_Research_2026-09-24.md` §8h). The `torch.library`
   custom-op fix now passes `device_check.py` on CUDA.
4. E = 1.08 BPB (5-rung) / 0.88 BPB (6-rung) are this family's asymptotes
   at ~20 bytes/param, not the entropy of the text.

Reproduce: run the notebook top to bottom; the ladder cell resumes
finished rungs automatically. ~2,200 A100-hours would carry the curve to
the 1B rung plus the matched baseline
([compute request](docs/OPERA_Compute_Request.md)).

## Earlier results: 22M params, word-level 10k vocab (the original matched protocol)

Original matched protocol (shared data pipeline/loss/eval with the
transformer baseline; see `docs/opera_paper_draft_v1.md`):

| model | in-length PPL | 257–512 | 513–768 | 769–1024 |
|---|---|---|---|---|
| OPERA free + left | 41.53 | 25.64 | 15.23 | 8.12 |
| Transformer NoPE | 40.32 | 26.77 | 16.57 | 8.94 |
| Transformer RoPE | 35.68 | 23.35 | 14.86 | 8.09 |

The distinctive result is the **position curve**: evaluated at 2× training
length, OPERA's per-position loss rises **+0.07 nats** vs **+0.19** for both
RoPE and NoPE transformers, and OPERA's best band lies *beyond* its training
length. The relative gap to RoPE shrinks monotonically with evaluation
length and reaches +0.4% at 4× the training context, the axis along which
attention's cost grows quadratically and OPERA's grows O(T log T).

**Honesty box.** (1) After article-level decontamination, OPERA stands at
75.78 in-length vs RoPE's 56.77 at the 22M rung; the like-for-like
decontaminated NoPE comparison and multi-seed replication are on the
roadmap below, and numbers from the original split should be read with
that caveat. (2) All results are ~22M params, single corpus, word-level
vocab (not comparable to subword-tokenized literature PPLs). (3) At that early
fold-only stage, OPERA was ~3× slower per step than the transformer and did not
yet beat transformers; see the [Headline Results](#headline-results-five-family-fineweb-edu-scaling-16k-extrapolation--attribution)
and [`OPERA-v11`](#opera-v11-sheaf-sequential-gdelta-and-byte-stem-dec-2026) sections above
for the subsequent `sheaf_seq` + `GDelta` (`P=32`) + byte-stem architecture and
fused Metal/Triton kernels.

## The falsification record

This project pre-registers hypotheses and retires falsified components in
writing (`docs/` contains the pre-registrations):

- The SO(3) rotation-manifold constraint: nulled twice (including a
  pre-committed rematch at greater compositional depth); retired.
- The structural bottleneck theory of forgetting: falsified *in reverse*, as
  one-hop access to early context halved early-context sensitivity.
  Early-context forgetting is a learned property of the objective, shared
  by OPERA, RoPE, and NoPE alike.
- Five consecutive readout-side arms (attend fold, salience, decay-bias,
  trajectory features, snapshot spine) nullified. The lever that works is
  objective-side: **multi-scale node supervision** gave −9.87 PPL at the
  toy rung (tree nodes already carry span-boundary signal unsupervised,
  (aux loss 6.18 vs 9.21 chance), and paying the objective for it
  improves the main readout.
- The ~100-byte context plateau was a **missing function, not a missing
  signal**: on MQAR the fold alone is at chance even a few tokens back,
  while a local-copy control solves it. That diagnosis led to the
  holographic memory.
- A causal short convolution in front of the memory (the H3 / Mamba /
  Canon-layer idea) was **null** at this scale: −2.1% on one seed,
  +3.2% on another.
- **The Clifford geometric product (`node_product`)** was falsified in a
  3-seed eager MPS ablation at d512 (`runs_reprs/repr_summary.json`):
  removing the third product path (`node_product='none'`, `1.8153` BPB)
  beats both an elementwise Hadamard control (`1.8296`) and the Hamilton
  product (`1.8356`) on every seed.
- **Nov 2026 depth-study nulls:** global memory key normalization
  (`hmem_key_norm='global'`), scale-balanced product
  (`product_scale='balanced'`), alternative `rot_free` optimizers
  (`rot_opt='adamw'/'rotor'`), leaf change-of-frame (`frame_mode='linear'`),
  and SOAP's 3k-step advantage washing out to parity with Muon by 9k steps.
  (Note: `hmem_conv=4` and `stream_conv=4`, which were neutral/mixed with
  quaternion Hebbian memory, turn strongly positive once paired with
  selective-erase `GDelta` + `sheaf_seq`.)
- **Dec 2026 Stages 1–5 & `OPERA-v11` falsifications:**
  - `tree_mode='off'` ablation (`OPERA-GDelta_v3_Structural_prereg.md` /
    Stages 3–5): removing the Fenwick tree loses `−0.0258 BPB` (`1.6354`
    vs `1.6096` at `3k`), confirming tree + `GDelta` synergy.
  - Dynamic byte chunking (`chunk_mode='spacebyte'` and `'hnet'`,
    `OPERA_Stage5_HOPERA_prereg.md`): routing entropy on byte boundaries at
    iso-compute (`15M` pooled FLOPs) lags flat `sheaf_seq` (`1.5740` vs
    `1.5130 BPB` at `3k`).
  - `hmem_decay='log_gated'` (`v11b`, `OPERA_v11_Bottleneck_Ablations_prereg.md`):
    Mamba-2 exponential decay preserves longer head half-lives (`42` vs `37`
    heads `>64` bytes) but prevents `SpacePunct` morphological resets,
    collapsing `L0` key rank (`4.13 → 3.22`) and regressing `+0.0074 BPB`.

## Research record

- [`docs/OPERA_Paper_Draft_v3.0.md`](docs/OPERA_Paper_Draft_v3.0.md): **Preprint manuscript** (*Position as Structure*) with full math, 5-family scaling, `16k` extrapolation, 11-way circuit knockout, and 98 references
- [`docs/OPERA_v11_Position_as_Structure_Math_Guide.md`](docs/OPERA_v11_Position_as_Structure_Math_Guide.md): **self-contained mathematical & implementation study guide**
- [`docs/OPERA_Complete_Master_Guide_v1_to_v11.md`](docs/OPERA_Complete_Master_Guide_v1_to_v11.md): **full project chronicle (`v1` to `v11`)**, verified scorecard, falsification archive, and systems handbook
- [`docs/OPERA_Architecture_Ledger.md`](docs/OPERA_Architecture_Ledger.md): **current experimental ledger** (Stages 0–5, `OPERA-v10`, and `OPERA-v11` `3k`/`9k` ablations & forensics)
- [`docs/OPERA_v10_Theoretical_Revision_prereg.md`](docs/OPERA_v10_Theoretical_Revision_prereg.md) & [`docs/OPERA_v11_Bottleneck_Ablations_prereg.md`](docs/OPERA_v11_Bottleneck_Ablations_prereg.md): **v10/v11 derivations & `9k` Chinchilla showdown**
- [`docs/OPERA_Stage4_Frontier_prereg.md`](docs/OPERA_Stage4_Frontier_prereg.md), [`docs/OPERA_Stage5_HOPERA_prereg.md`](docs/OPERA_Stage5_HOPERA_prereg.md), [`docs/OPERA_Lattice_prereg.md`](docs/OPERA_Lattice_prereg.md), [`docs/OPERA_GDelta_prereg.md`](docs/OPERA_GDelta_prereg.md): pre-registered design & diagnostic logs from `GDelta` through `sheaf_seq`
- [`docs/OPERA_Mechanisms_Guide.md`](docs/OPERA_Mechanisms_Guide.md): every arm, fold, geometry knob, and optimization knob explained
- [`docs/OPERA_Recall_Research_2026-09-24.md`](docs/OPERA_Recall_Research_2026-09-24.md): the recall diagnosis (MQAR), quaternion holographic memory, gated decay, `v8` scale-up to 385M, and `rot_free` audit
- [`docs/OPERA_Speed_and_Design_2026-09-24.md`](docs/OPERA_Speed_and_Design_2026-09-24.md): kernel and fold speed work (downsweep fold, fused Metal kernels, width vs depth cost)
- `docs/OPERA_Literature_Scan_2026-09-24.md`,
  `docs/OPERA_Redundancy_Research_2026-09-24.md`,
  `docs/OPERA_Readout_survey.md`: the surveys behind the stream head,
  the memory and the null arms
- `docs/OPERA_Technical_Reference.md`, `docs/OPERA_Resonance_Framework.md`,
  `docs/OPERA_Scan_Arm_Design.md`, `docs/OPERA_v9_tree_prereg.md`,
  `docs/OPERA_v8.10_timeline_prereg.md`: mathematical foundation and earlier lines

## Roadmap

- Over-trained sub-billion flagship scaling (`202.9M`, `1024×11` at `>80` bytes/parameter using `WSD` + `T=2048` SmolLM2-style domain cooldown, assistant SFT, and `min_p = 0.08` decoding in [`colab/OPERA_v11_Flagship_Demo.ipynb`](colab/OPERA_v11_Flagship_Demo.ipynb))
- Multi-level fused Triton tree/downsweep kernel optimization to close the `~1.89x` short-sequence (`T = 1,024`) per-step kernel gap against cuDNN FlashAttention-2 and scale native `8k–64k` training
- Cross-crawl n-gram decontamination audit and direct `MambaByte` comparison on identical memory-mapped byte pools
- Decontaminated-split re-measurement of the 22M word-level comparisons and `msup` + curriculum checks

## Citation

```bibtex
@article{hafez2026position,
  author = {Hafez, Merna},
  title  = {Position as Structure: Scaling Attention-Free, Position-Encoding-Free
            Language Models via Dyadic Fenwick Trees and Associative Fast-Weight Memory},
  year   = {2026},
  url    = {https://github.com/Merna-Khalid/OPERA-LM}
}

@software{hafez2026opera,
  author = {Hafez, Merna},
  title  = {OPERA-LM: Spinor Fenwick-Tree Language Modeling with No
            Positional Encodings},
  year   = {2026},
  url    = {https://github.com/Merna-Khalid/OPERA-LM}
}
```

## License

MIT (see [`LICENSE`](LICENSE)).
