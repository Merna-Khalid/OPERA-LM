# OPERA GDelta-v3: Deep Macro-Architectural Bottleneck Sweep

**Date:** 2026-12-07
**Status:** OPEN (Stage 2 Seed-42 screen pre-registered prior to training `gd3_*` arms; combined stack rematch deferred to Stage 3)
**Branch / Codebase:** `opera-lm` (`depth-study`), `docs/OPERA_GDelta_v3_Structural_prereg.md`

---

## 1. Motivation: Five Deep Structural Bottlenecks in `gd_p8_h200`

While Stage 1a (`docs/OPERA_GDelta_v2_prereg.md`) already showed two iso-parameter improvements within the existing `gd_p8_h200` macro-wiring (`gd2_L3_d320`: `1.6589 BPB` `−0.0075`; `gd2_noaux`: `1.6605 BPB` `−0.0059`, plus `gd2_p32_h53` reaching `1.6081 BPB` `0.839x` on `4k` OOD), inspecting `OperaSpinorFenwickTree.forward()` reveals five structural bottlenecks still shared across all `gd_*` / `gd2_*` arms:

1. **No direct memory residual highway & no post-retrieval FFN (`GD3-S1`, `block_mode='clean_split'`):**
   Every layer currently computes `current = current + cross_mlp(prefix + hmem_o(r))`, pushing associative recall through a bottlenecked `GELU` MLP before the residual stream and leaving zero post-retrieval FFN. Unlike legacy `block_mode='split'`, `clean_split` places `mix_out(prefix)` and `mem_out` (`hmem_o`) in parallel on the direct pre-FFN residual (`current = current + mix_out(prefix) + mem_out`), followed by pre-norm SwiGLU (`current = current + SwiGLU(LN(current))`), eliminating both the extra `d × d` bottleneck on memory and non-linear interference on linear induction pathways.
2. **Layer-0 `gdelta` blindness to multi-scale Fenwick tree context (`GD3-S2`, `hmem_tree_cond`):**
   `gdelta` currently reads only `x_hmem = current` (4-byte `stream_conv` window at Layer 0). Adding gated normalized tree prefix (`x_hmem = norm(current) + tree_gate * RMSNorm(prefix)`, zero-init `tree_gate`) disambiguates repeated short n-grams by multi-scale dyadic context.
3. **Unnormalized `gdelta` inputs & missing per-head `RMSNorm(P)` + `SiLU` output gate (`GD3-S3`, `hmem_head_norm + hmem_out_gate`):**
   Replaces coupled `LayerNorm(H*P)` on unbounded `S_t q_t` with per-head `RMSNorm(P)` (`hmem_head_norm=True`), normalized inputs (`hmem_in_norm=True`), and Gated-DeltaNet per-slot `SiLU(W_og x)` output gating (`hmem_out_gate=True`).
4. **Sigmoid forget saturation vs Mamba-2/GDN log-space decay (`GD3-S4`, `hmem_decay='log_gated'`):**
   Replaces `sigmoid(logit + fg)` with `exp(-exp(log_rate) * softplus(dt_bias + fg))` initialized to the exact same `8..4096` byte half-life spread (`hmem_delta_beta_max=2.0`), preserving fine gradient resolution near `α ∈ [0.99, 0.9995]`.
5. **Sequential Fenwick fold compression before query access (`GD3-S5`, `fenwick_attn_heads=8`):**
   Augments the `downsweep` Fenwick fold with `O(T log T)` 8-head QK-RMSNorm content-addressed attention directly over each token's `<= log2(T)` active Fenwick ancestor nodes (`zeros` `fa_gain` at init, bitwise decoder parity verified `< 1e-5`).

---

## 2. Stage 2 Protocol: Iso-Parameter (`~5.69M`) Seed-42 Structural Screen

All Stage-2 arms match `gd_p8_h200` (`5,690,087` params) within `±0.12%` and train for `3,000` steps (`batch=8`, `T=1024`, SimpleWiki `bytes`, `seed=42`, `device='mps'`, `optimizer='muon'`, `muon_lr=0.02`, `muon_include='fusion_gate'`, `muon_wd=0.01`, `aux_anneal_frac=0.5`), followed by `eval_position.py` (`4k` held-out pool `assets/packed_bytes_T1024_all.test.pkl`, `236` docs):

| Hypothesis | Arm | Key Structural Configuration | Target Params | Δ Params |
| :--- | :--- | :--- | :---: | :---: |
| Baseline | `gd_p8_h200` | `d=384, L=2, H=200, P=8, coupled GELU` | `5,690,087` | `0.000%` |
| **GD3-S1** | `gd3_clean_split` | `block_mode='clean_split', ffn_type='swiglu', ffn_dim=384, H=200` | `5,689,319` | `-0.014%` |
| **GD3-S2** | `gd3_tree_cond` | `hmem_in_norm=True, hmem_tree_cond=True, H=200` | `5,691,623` | `+0.027%` |
| **GD3-S3** | `gd3_headnorm_og` | `hmem_in_norm=True, hmem_head_norm=True, hmem_out_gate=True, H=153` | `5,687,499` | `-0.045%` |
| **GD3-S4** | `gd3_logdecay_b2` | `hmem_decay='log_gated', hmem_delta_beta_max=2.0, H=200` | `5,690,487` | `+0.007%` |
| **GD3-S5** | `gd3_fenwick_attn` | `fenwick_attn_heads=8, H=139` | `5,649,685` | `-0.710%` |

### Promotion Rule into Final Combined Stack (Stage 3)
Any structural mechanism from Stage 2 (`GD3-S1..S5`) or Stage 1a (`GD2-A1..A6`) that improves SimpleWiki `T=1024` ID BPB (`<= 1.6634`) or delivers major `4k` OOD gain (`<= 1.9722` without unacceptable ID trade-off) will be combined into the final iso-parameter (`~5.69M`) Stage-3 stack (`gd_v3_stack`) evaluated across 3 seeds and a `9,000`-step packed-pool rematch against `tf_rope_5m_best_pool_9k` (`1.4296 BPB` ID, `0.9386 BPB` `4k`).

---

## 3. Stage 2 Results Log (Seed 42, SimpleWiki `T=1024`, `3,000` steps + `4k` Held-Out Pool `eval_position.py`)

| Arm | Exact Params | Δ Params | Time (min) | SW ID BPB | Δ vs `1.6664` | `nan_skips` | `1-1024` BPB | `1025-2048` BPB | `2049-4096` BPB (`4k/1k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gd_p8_h200` (baseline) | `5,690,087` | `0.000%` | `24.4` | `1.6664` | `0.0000` | `0` | `2.1962` | `2.0174` (`0.919x`) | `2.0022` (`0.912x`) |
| `gd3_clean_split` | `5,689,319` | `-0.013%` | `19.2` | `1.6682` | `+0.0018` | `0` | **`2.1878`** | `2.0447` (`0.935x`) | `2.0350` (`0.930x`) |
| **`gd3_tree_cond`** | `5,691,623` | `+0.027%` | `18.6` | **`1.6640`** | **`−0.0023`** | `0` | **`2.1891`** | `2.0450` (`0.934x`) | `2.0291` (`0.927x`) |
| `gd3_headnorm_og` | `5,687,499` | `-0.045%` | `19.5` | `1.7039` | `+0.0376` | `0` | `2.4177` | `2.2894` (`0.947x`) | `2.2754` (`0.941x`) |
| `gd3_logdecay_b2` | `5,690,487` | `+0.007%` | `18.8` | `1.6786` | `+0.0123` | `0` | `2.2917` | `2.1441` (`0.936x`) | `2.1328` (`0.931x`) |
| `gd3_fenwick_attn` | `5,649,685` | `-0.710%` | `44.8` | `1.6868` | `+0.0204` | `0` | `2.2937` | `2.1464` (`0.936x`) | `2.1361` (`0.931x`) |

- **Key Stage-2 findings:**
  - `gd3_tree_cond` improves both SimpleWiki ID (`1.6640 BPB`, `−0.0023`) and `1-1024` long-doc BPB (`2.1891` vs `2.1962`) at `H=200` (`+0.027%` params, `18.6m`).
  - `gd3_clean_split` beats `gd_p8_h200` on `1-1024` long-doc BPB (`2.1878` vs `2.1962`; and `1.5661` vs `1.6032` in the 4-doc long-doc X-ray) while waking the Fenwick tree up `3.5x` (`L0` ablation delta `+1.5806` vs `+0.4445`), though `L1` memory stays flat (`+0.5534`), motivating explicit inter-layer connections (`OPERA-Lattice`: shared `S^(0)` multi-hop read, `v`/`r` cross-layer highway, vertical Fenwick lattice, DenseFormer cross-layer routing).
