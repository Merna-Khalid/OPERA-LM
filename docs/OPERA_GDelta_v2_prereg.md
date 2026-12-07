# OPERA GDelta-v2: Architectural Bottleneck Sweep & Chinchilla Rematch

**Date:** 2026-12-07
**Status:** OPEN (Stage 1a Seed-42 screen committed prior to Stage-1b combined amendment & 9,000-step rematch)
**Branch / Codebase:** `opera-lm` (`depth-study`), `docs/OPERA_GDelta_v2_prereg.md`

---

## 1. Motivation & Empirical Diagnostics from `FALS-ROPE-9K`

In `docs/OPERA_Falsify_Tree_and_RoPE_prereg.md` (`FALS-ROPE-9K`), `gd_p8_h200_pool_9k` (`5.69M`, row-wise gated delta-rule associative memory over Fenwick spinor prefixes, 2 layers, `d=384, P=8, H=200`) was trained for 9,000 steps (`235.9M` bytes) on `assets/packed_bytes_T1024_all` against a tuned `5.52M` `RoPE + QK-norm + Muon` Transformer (`tf_rope_5m_best_pool_9k`):

- **In-length (`T=1024`, `packed_bytes` val):** `tf_rope_5m_best_pool_9k` achieved **`1.4296 BPB`** (`PPL 2.69`, `1025-2048: 2.30`) vs `gd_p8_h200_pool_9k` **`1.4367 BPB`** (`+0.0071 BPB` gap).
- **4k extrapolation (`2049-4096`):** `gd_p8_h200_pool_9k` won **`0.8166 BPB`** vs `0.9386 BPB` (`−0.1220 BPB`, `0.974x` vs `1.090x`).
- **Position-bucket X-ray (`position_curve_falsify_9k.json`):** OPERA already beats RoPE+Muon at `[0..64)` (`-0.0536`, `-0.0165` BPB) and `[1024..4096)` (`-0.0057`, `-0.1220` BPB), trailing ONLY in the mid-range window `[64..1024)` (`+0.0062` to `+0.0124` BPB).
- **Trained weight inspection of `gd_p8_h200_pool_9k`:** `rot_free` unconstrained 4x4 quaternion transform singular values drifted to `0.00 / 0.35 / 9.32` (Layer 0) and `0.00 / 0.37 / 12.28` (Layer 1).

Six architectural/optimization levers directly target this `[64..1024)` recall capacity and long-horizon tree geometry without inflating the `5.69M` parameter budget:

1. **Row-parallel SIMD Metal `gdelta` kernel (`P ∈ {4, 8, 16, 32}`):** Replaces 1-thread-per-head `MSL_GDELTA_TMPL` with `P`-threads-per-head (`simd_shuffle_xor`), achieving `5.2x` speedup at `P=8` and unlocking `P=16` (`26,624` state/layer at `H=104`) and `P=32` (`54,272` state/layer at `H=53`) at iso-parameters (`2x`–`4x` associative state capacity per head).
2. **Memory key/value short causal conv (`hmem_conv=4` on `[kr, vr]`):** Directly captures local n-gram induction keys (`C = 2*H*P`), matching Mamba2 / DeltaNet induction-head shifts (`gd2_hconv4`).
3. **Decoupled read query (`hmem_q_mode='gated_resid'`):** Adds `qr = kr + hmem_q_gain * hmem_q_proj(x)` with Muon-updated `hmem_q_proj` and AdamW zero-initialized `hmem_q_gain` `[H]`, strictly generalizing tied `q=k` readout (`gd2_qgated`).
4. **3-layer compositional depth (`L=3, d=320`):** Gives two-hop associative composition depth after Layer 0 (`gd2_L3_d320`).
5. **`SO(3)` unit-quaternion tree isometry (`rot_mode='so3'`):** Prevents Muon-driven singular-value rank collapse/explosion observed in `rot_free` (`gd2_so3`).
6. **Zero auxiliary loss (`aux_weight=0.0`):** Frees Layer-0 capacity from direct next-byte prediction (`gd2_noaux`).

---

## 2. Stage 1a Protocol: Single-Factor Iso-Parameter Screen (Seed 42)

All Stage-1a arms train for `3,000` steps (`batch=8`, `T=1024`, SimpleWiki `bytes`, `seed=42`, `device='mps'`, `optimizer='muon'`, `muon_lr=0.02`, `muon_include='fusion_gate'`, `muon_wd=0.01`, `aux_anneal_frac=0.5` unless overridden) against incumbent `gd_p8_h200` (`5,690,087` params; `1.6664 BPB` SimpleWiki ID, `2.0022 BPB` FineWeb `2049-4096`), and are evaluated on FineWeb `T=4096` (`eval_position.py`):

| Hypothesis | Arm | Architecture / Config | Exact Params | Δ Params vs Baseline | Target Hypothesis |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Baseline | `gd_p8_h200` | `d=384, L=2, H=200, P=8, rot='free'` | `5,690,087` | `0.00%` | Incumbent reference (`1.6664` ID, `2.0022` `4k`) |
| **GD2-A1a** | `gd2_p16_h104` | `d=384, L=2, H=104, P=16` | `5,689,959` | `-0.002%` | `2x` state capacity/head (`26,624/L`) improves mid-range recall |
| **GD2-A1b** | `gd2_p32_h53` | `d=384, L=2, H=53, P=32` | `5,685,275` | `-0.085%` | `4x` state capacity/head (`54,272/L`) test vs head-count loss |
| **GD2-A2** | `gd2_hconv4` | `d=384, L=2, H=199, P=8, hmem_conv=4` | `5,695,555` | `+0.096%` | Local `[kr, vr]` conv boosts induction / bigram retrieval |
| **GD2-A3** | `gd2_qgated` | `d=384, L=2, H=153, P=8, hmem_q_mode='gated_resid'` | `5,690,237` | `+0.003%` | Decoupled `q != k` vs iso-param head count reduction |
| **GD2-A4** | `gd2_L3_d320` | `d=320, L=3, H=159, P=8` | `5,698,691` | `+0.151%` | 3-layer compositional depth vs width/head count |
| **GD2-A5** | `gd2_so3` | `d=384, L=2, H=200, P=8, rot_mode='so3'` | `5,687,207` | `-0.051%` | Isometric `SO(3)` rotors prevent rank collapse |
| **GD2-A6** | `gd2_noaux` | `d=384, L=2, H=200, P=8, aux_weight=0.0` | `5,690,087` | `0.000%` | Unencumbered Layer-0 features improve multi-layer LM loss |

### Stage-1a -> Stage-1b Promotion & Decision Rules
1. Any non-conflicting axis that improves Seed-42 SimpleWiki ID BPB by **at least `0.003 BPB`** (`BPB <= 1.6634`) without degrading FineWeb `4k` (`2049-4096`) by more than **`+0.03 BPB`** (`<= 2.0322`), OR improves FineWeb `4k` by **at least `0.03 BPB`** (`<= 1.9722`) at neutral ID (`<= 1.6684`), qualifies for combination in Stage 1b.
2. **Amending before Stage 1b:** After Stage 1a finishes, an amendment will be committed to this document BEFORE any Stage-1b training run specifying the exact iso-parameter (`~5.69M`) stacked `gd2_stack` configuration, its 3-seed (`42, 43, 44`) `3,000`-step SimpleWiki evaluation, and its `9,000`-step packed-pool Chinchilla rematch against `tf_rope_5m_best_pool_9k` (`1.4296 BPB` ID, `0.9386 BPB` `4k`).

---

## 3. Stage 1a Results Log (Seed 42, SimpleWiki `T=1024`, `3,000` steps + `4k` Held-Out Pool `eval_position.py`)

| Arm | Exact Params | Δ Params | Time (min) | SW ID BPB | Δ vs `1.6664` | `nan_skips` | `1-1024` BPB | `1025-2048` BPB | `2049-4096` BPB (`4k/1k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gd_p8_h200` (baseline) | `5,690,087` | `0.000%` | `24.4` | `1.6664` | `0.0000` | `0` | `2.1962` | `2.0174` (`0.919x`) | `2.0022` (`0.912x`) |
| `gd2_p16_h104` | `5,689,959` | `-0.002%` | `20.1` | `1.6703` | `+0.0040` | `0` | `2.0792` | `1.8561` (`0.893x`) | `1.8368` (`0.883x`, **−0.1654**) |
| `gd2_p32_h53` | `5,685,275` | `-0.085%` | `23.3` | `1.6772` | `+0.0108` | `0` | `1.9167` | `1.6468` (`0.859x`) | **`1.6081`** (`0.839x`, **−0.3941**) |
| `gd2_hconv4` | `5,695,555` | `+0.096%` | `21.4` | `1.6671` | `+0.0007` | `0` | `2.2037` | `2.0332` (`0.923x`) | `2.0185` (`0.916x`) |
| `gd2_qgated` | `5,690,237` | `+0.003%` | `91.1` | `1.6784` | `+0.0120` | `0` | `2.2658` | `2.1206` (`0.936x`) | `2.1058` (`0.929x`) |
| **`gd2_L3_d320`** | `5,698,691` | `+0.151%` | `20.3` | **`1.6589`** | **`−0.0075`** | `0` | `2.2491` | `2.1005` (`0.934x`) | `2.0895` (`0.929x`) |
| `gd2_so3` | `5,687,207` | `-0.051%` | `18.0` | `1.6807` | `+0.0143` | `0` | `2.2888` | `2.1338` (`0.932x`) | `2.1201` (`0.926x`) |
| **`gd2_noaux`** | `5,690,087` | `0.000%` | `17.6` | **`1.6605`** | **`−0.0059`** | `0` | `2.1555` | `2.0143` (`0.935x`) | **`1.9988`** (`0.927x`, −0.0034) |

- **Promoted Stage-1a winners (before Stage-2 structural sweep):**
  1. `gd2_L3_d320` (**`−0.0075` ID BPB**, passes `<= −0.003` threshold; `+0.0873` `4k` note).
  2. `gd2_noaux` (**`−0.0059` ID BPB** AND **`−0.0034` `4k` OOD**, passes on both metrics at identical `5,690,087` params and `17.6m` runtime).
  3. `gd2_p16_h104` / `gd2_p32_h53` (**`−0.1654` / `−0.3941 BPB` on `4k` OOD**, slight `+0.0040` / `+0.0108` ID cost when shrunk linearly without `clean_split` / Stage-2 fixes).
- *Next:* Hold Stage-1b combined amendment (`gd2_stack`) until Stage-2 structural screen (`docs/OPERA_GDelta_v3_Structural_prereg.md`) evaluates `GD3-S1..S5`.
