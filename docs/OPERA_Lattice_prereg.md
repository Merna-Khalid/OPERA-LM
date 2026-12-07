# OPERA-Lattice: Cross-Layer Associative Memory & Dyadic Tree Integration

**Date:** 2026-12-07
**Status:** OPEN (Stage 3 Seed-42 screen pre-registered prior to `lat_*` training)
**Branch / Codebase:** `opera-lm` (`depth-study`), `docs/OPERA_Lattice_prereg.md`

---

## 1. Empirical Diagnosis: Why Deeper OPERA Layers Were Starved

CPU activation and layer-ablation X-rays on the finished Stage-1a/2 checkpoints (`gd_p8_h200`, `gd_p8_h200_pool_9k`, `gd2_L3_d320`, `gd3_clean_split`) revealed that deeper layers contributed `< 10%` of Layer 0's predictive power because inter-layer connections were broken:

| Trained Checkpoint | Layer | Zeroing Tree (`ΔBPB`) | Zeroing `gdelta` Mem (`ΔBPB`) | Input RMS → Update RMS |
| :--- | :---: | :---: | :---: | :---: |
| `gd_p8_h200_pool_9k` (`L=2`) | **L0** | `+0.4810` | **`+2.4686`** | `1.00 → 1.37` |
| | **L1** | `+0.0747` (`6.4×` drop) | `+0.5784` (`4.3×` drop) | `1.66 → 4.75` (`cos = 0.38`) |
| `gd2_L3_d320` (`L=3`) | **L0** | `+0.3384` | **`+2.4796`** | `1.01 → 1.22` |
| | **L1** | `+0.0965` | `+0.5524` | `1.65 → 1.26` |
| | **L2** | `+0.0844` | `+0.1813` (`13.7×` drop) | `2.38 → 2.65` (`cos = 0.44`) |
| `gd3_clean_split` (`L=2`) | **L0** | **`+1.5806`** (`3.5×` jump) | `+2.1522` | `0.99 → 1.92` |
| | **L1** | **`+0.2387`** (`3.2×` jump) | `+0.5534` | `2.33 → 3.32` |

`gd3_clean_split` fixed *intra-layer* tree/memory interference (dropping 4-doc long-context BPB from `1.6032` to `1.5661`), yet `L1` memory stayed flat (`+0.5534`) because:
1. Associative memory states $S_t^{(0)}$, retrieved values $r_t^{(l-1)}$, and clean write values $v_t^{(0)}$ are discarded after Layer 0.
2. Fenwick node pyramids `levels^(l-1)[k]` are recomposed from scratch at every layer.
3. The residual stream `cur` balloons (`1.00 → 1.66 → 2.38`), burying raw byte identity $x^{(0)}$.

---

## 2. The Three Zero-State-Growth Inter-Layer Wires (`OPERA-Lattice`)

Added to `OperaSpinorFenwickTree` and `OperaDecoder` (`+0` persistent `OperaDecoder` state floats; `selftest` `ALL PASS`, decoder diff `9.54e-07`):

1. **`hmem_lattice=True` (Cross-Layer Associative Memory Highway):**
   - **Multi-hop shared-state read:** Layer `l >= 1` projects its normalized key `kr_f` through per-head `hmem_lat_uhop[l-1]` (`[H, P, P]`, identity-init, batched-Muon) and queries Layer 0's live causal state $S_t^{(0)}$ via `gdelta_qk_core`, gated by zero-init `hmem_lat_hop_gate[l-1]` (`[H]`).
   - **Readout-to-key pointer relay:** Normalized previous layer retrieval `r^(l-1)` projects through `hmem_lat_wrk[l-1]` (`[H, P, P]`) into Layer `l`'s key `kr_f` via zero-init `hmem_lat_rk_gate[l-1]`.
   - **Value residual (`v^(0)` highway):** Clean `v^(0)` feeds directly into deeper-layer values `v^(l)` via zero-init `hmem_lat_v0_gate[l-1]`.
2. **`tree_lattice=True` (Vertical Fenwick Lattice):**
   - For level `k >= 1`, RMS-normalized `levels^(l-1)[k]` injects directly into `levels^(l)[k]` via zero-init `tree_lat_gate[l-1]` (`[16, nb]`), exact `O(log T)` in `OperaDecoder`.
3. **`dense_stream=True` (DenseFormer Cross-Layer Stream Routing):**
   - Layer `l >= 1` receives learned linear combination `sum_{j <= l} dense_alpha[l-1][j] * h_j` initialized at `[0, ..., 0, 1]`.

---

## 3. Stage 3 Controlled Iso-Parameter Screen (`~5.69M`, `L=3, d=320`, Seed 42)

All 4 arms share `d=320, nb=80, L=3, block_mode='clean_split', ffn_type='swiglu', ffn_dim=320, hmem_in_norm=True, hmem_tree_cond=True, aux_weight=0.0, trim_fusion_gate=True, stream_conv=4, node_product='none'` and train on SimpleWiki `T=1024` (`3,000` steps, `batch=8`, `seed=42`, `device='mps'`) + `4k` held-out `eval_position.py`:

| Arm | `H` | `P` | Lattice Wires | Target Params | Δ vs `gd_p8_h200` | Hypothesis |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| `lat_ctrl_L3` | `159` | `8` | None (Stage 1a/2 stacked control) | `5,699,651` | `+0.168%` | Baseline from combining `L=3 + noaux + clean_split + tree_cond` |
| `lat_mem_L3` | `157` | `8` | `hmem_lattice` only | `5,690,757` | `+0.012%` | Isolates cross-layer `S^(0)` multi-hop + `r->k` relay + `v^(0)` highway |
| `lat_full_L3_p8` | `157` | `8` | `hmem_lattice + tree_lattice + dense_stream` | `5,693,322` | `+0.057%` | Full 3-wire lattice at `P=8` (`H=157`) |
| `lat_full_L3_p16` | `80` | `16` | `hmem_lattice + tree_lattice + dense_stream` | `5,655,550` | `-0.607%` | Full 3-wire lattice at `P=16` (`2.04×` state/L) |

---

## 3b. Literature-Verified Stage 3b (`OPERA-Lattice-v2`) Amendment

**Amendment Timestamp:** 2026-12-07 (registered *before* launching any `lat2_*` arm; §1–§3 above untouched).

Stage-3a Batch 1 established a massive baseline gain from `lat_ctrl_L3` (`1.6323 BPB`, `−0.0341 BPB` vs `gd_p8_h200`), while naive zero-init static `hmem_lattice` in `lat_mem_L3` (`1.6344 BPB`, `+0.0021 BPB` slower/worse) failed to improve over `lat_ctrl_L3`. Auditing our wires against 2024–2026 papers (`ResFormer` [arXiv:2410.17897](https://arxiv.org/abs/2410.17897), `RWKV-7` [arXiv:2503.14456](https://arxiv.org/abs/2503.14456), `Peri-LN` [arXiv:2502.02732](https://arxiv.org/abs/2502.02732) / `OLMo 2` [arXiv:2501.00656](https://arxiv.org/abs/2501.00656), `Hymba` [arXiv:2411.13676](https://arxiv.org/abs/2411.13676), `YOCO` [arXiv:2405.05254](https://arxiv.org/abs/2405.05254), `DenseFormer` [arXiv:2402.02622](https://arxiv.org/abs/2402.02622), and DeepSeek `mHC` [arXiv:2512.24880](https://arxiv.org/abs/2512.24880)) yields four precise replacements (`selftest` `test_opera_lattice_v2` `ALL PASS`, `OperaDecoder` diff `5.96e-07`, `+0` persistent state):

1. **`peri_ln=True` (`Peri-LN` + `Hymba` Branch Norm):** Wrap sublayer outputs in output `RMSNorm` initialized to `(2L)^(-1/2)` — `peri_tree_norm(mix_out(prefix))` (parallel branch norm matching `hmem_norm` on `mem_out` with per-channel `hmem_gain=1`), `peri_mix_norm(out_mix)` before residual addition, and `peri_ffn_norm(ffn(...))` — eliminating exponential residual stream variance growth.
2. **`hmem_v0_lerp=True`, `hmem_v0_rank=32` (`ResFormer` + `RWKV-7` `v_first` Convex Lerp):** Replace static `0`-init `v + g_v0 * v0` with token-dependent LoRA-gated convex interpolation $v^{(l)} \leftarrow v^{(l)} + \sigma(W_{\text{up}} W_{\text{down}} x^{(l)}) \odot (v^{(0)} - v^{(l)})$, initialized cleanly at `0.5` (`bias=0`).
3. **`dense_stream='convex'` (`DenseFormer` + `mHC` Simplex Manifold):** Constrain depth-wise input weights via `softmax(dense_alpha)` initialized strictly inside the simplex (`[0.1/(l+1), ..., 0.9]`).
4. **`hmem_lattice='yoco'` (`YOCO` Shared-State Read):** Keep only the multi-hop query $S_t^{(0)} q_{\text{hop},t}^{(l)}$ across layers; omit unverified `r->k` pointer relay (`hmem_lat_wrk`) and static `g_v0`.

All 5 arms share `_LAT_BASE` (`L=3, d=320, nb=80, block_mode='clean_split', ffn_type='swiglu', ffn_dim=320, hmem_in_norm=True, hmem_tree_cond=True, aux_weight=0.0, trim_fusion_gate=True, stream_conv=4, node_product='none'`) at SimpleWiki `T=1024`, `3,000` steps, `batch=8`, `seed=42`, `device='mps'`:

| Arm | `H` | `P` | Upgrades Enabled | Params (`Δ` vs `5,690,087`) | Hypothesis |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `lat2_peri_L3` | `158` | `8` | `peri_ln` | `5,678,474` (`-0.204%`) | Isolates `Peri-LN + Hymba` branch norm vs `lat_ctrl_L3` |
| `lat2_rwkv_mhc_L3_p8` | `157` | `8` | `+ hmem_v0_lerp + dense_stream='convex'` | `5,684,307` (`-0.102%`) | Adds `RWKV-7` `v_first` `lerp` + `mHC` convex depth stream |
| `lat2_yoco_L3_p8` | `156` | `8` | `+ hmem_lattice='yoco'` | `5,679,507` (`-0.186%`) | Tests `YOCO` Layer-0 state hopping on top of `RWKV-7 + mHC` |
| `lat2_rwkv_mhc_L3_p16` | `82` | `16` | `P=16` variant of `lat2_rwkv_mhc_L3_p8` | `5,696,523` (`+0.113%`) | Pre-registered `P=16` gate if `lat2_rwkv_mhc_L3_p8 <= lat2_yoco_L3_p8` (or within `0.0015 BPB`) |
| `lat2_yoco_L3_p16` | `81` | `16` | `P=16` variant of `lat2_yoco_L3_p8` | `5,689,989` (`-0.002%`) | Pre-registered `P=16` gate if `lat2_yoco_L3_p8` beats `lat2_rwkv_mhc_L3_p8` by `> 0.0015 BPB` |

---

## 4. Results Log

### Stage 3a & 3b Controlled Iso-Parameter Summary (`~5.69M`, Seed 42, SimpleWiki `T=1024`, `3,000` Steps, `nan_skips=0` on All)

| Arm | Params | ID BPB | `Δ` vs `gd_p8_h200` | ID PPL | RMT PR | `1–1024` OOD | `1025–2048` OOD | `2049–4096` OOD (`4k/1k`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gd_p8_h200` *(Stage 0 base)* | `5,690,087` | `1.6664` | `0.0000` | `3.17` | — | `2.1962` | `2.0174` | `2.0022` (`0.912×`) |
| `gd2_p16_h104` *(Stage 1a `P=16`)* | `5,689,959` | `1.6703` | `+0.0040` | `3.18` | — | `2.0792` | — | `1.8368` (`0.883×`) |
| `lat_ctrl_L3` *(Stage 3a control)* | `5,699,651` | `1.6323` | `−0.0341` | `3.10` | `40.4 / 320` | `2.1997` | `2.0456` | `2.0348` (`0.925×`) |
| `lat_mem_L3` *(naive `hmem_lattice`)* | `5,690,757` | `1.6344` | `−0.0320` | `3.10` | `37.6 / 320` | `2.1617` | `2.0138` | `1.9983` (`0.924×`) |
| `lat2_peri_L3` *(`+ peri_ln`)* | `5,678,474` | `1.6219` | `−0.0445` | `3.08` | `50.7 / 320` | `2.1824` | `2.0350` | `2.0230` (`0.927×`) |
| `lat2_rwkv_mhc_L3_p8` | `5,684,307` | `1.6217` | `−0.0447` | `3.08` | `50.7 / 320` | `2.1494` | `2.0042` | `1.9918` (`0.927×`) |
| `lat2_yoco_L3_p8` | `5,679,507` | `1.6230` | `−0.0434` | `3.08` | **`53.8 / 320`** | `2.1732` | `2.0170` | `2.0010` (`0.921×`) |
| **`lat2_rwkv_mhc_L3_p16`** | `5,696,523` | **`1.6096`** | **`−0.0568`** | **`3.05`** | `51.5 / 320` | **`1.9189`** | **`1.7173`** | **`1.6934`** (**`0.882×`**) |

- `4k` OOD evaluated on `236` held-out documents (`× 4096` bytes) from `assets/packed_bytes_T1024_all.test.pkl` via `experiments/eval_position.py` (`runs_reprs/position_curve_lat_s3.json.json`).
- Per Stage-3b gate (`lat2_rwkv_mhc_L3_p8` `1.6217` beat `lat2_yoco_L3_p8` `1.6230`), `lat2_rwkv_mhc_L3_p16` ran at `P=16` and dropped **both** ID BPB (`1.6096`, **beating 9,000-step 9.48M `dp4_d512_ann_9k`'s `1.6152` in 3,000 steps**) and `4k` OOD BPB (**`1.6934`**, **`−0.3088 BPB`** vs `gd_p8_h200` and **`−0.1434 BPB`** vs `gd2_p16_h104`).

### Post-Training CPU X-Ray (`4` Held-Out `512`-Byte Docs, `assets/packed_bytes_T1024_all.test.pkl`)

| Arm | Layer | `cur` RMS | `mix` upd RMS | `ffn` upd RMS | Zero Tree `ΔBPB` | Zero `gdelta` `ΔBPB` | Extras (`v0_gate` / `dense_stream`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `lat_ctrl_L3` (`1.5486`) | L0 | `1.058` | `1.621` | `0.355` | `+1.2899` | `+1.3623` | — |
| | L1 | `2.187` | `1.735` | `0.894` | `+0.1210` | `+0.6292` | — |
| | L2 | **`3.401`** | `3.595` | **`4.213`** | `+0.1057` | `+0.4624` | — |
| `lat2_peri_L3` (`1.5488`) | L0 | `0.932` | `0.451` | `0.364` | `+0.0425` | `+2.8448` | — |
| | L1 | `0.839` | `0.454` | `0.362` | `+0.0112` | **`+1.2442`** | — |
| | L2 | `1.031` | `0.593` | `0.497` | `+0.0172` | `+0.5948` | — |
| `lat2_rwkv_mhc_L3_p8` (`1.5842`) | L0 | `0.910` | `0.469` | `0.384` | `+0.0444` | `+2.6192` | `dense_L1: [0.0765, 0.9235]` |
| | L1 | `0.775` | `0.467` | `0.381` | `+0.0152` | **`+1.0548`** | `v0_gate=0.400`; `dense_L2: [0.0841, 0.0555, 0.8604]` |
| | L2 | `0.916` | `0.591` | `0.490` | `+0.0298` | **`+0.7864`** | `v0_gate=0.497` |
| **`lat2_rwkv_mhc_L3_p16`** (`1.5510`) | L0 | `0.903` | `0.477` | `0.393` | `+0.0390` | `+2.6635` | `dense_L1: [0.0674, 0.9326]` |
| | L1 | `0.796` | `0.472` | `0.390` | `+0.0192` | **`+0.9595`** | `v0_gate=0.384`; `dense_L2: [0.0732, 0.0488, 0.8780]` |
| | L2 | **`0.937`** | **`0.577`** | **`0.506`** | `+0.0134` | **`+0.6822`** | `v0_gate=0.519` |

**X-Ray Takeaways:**
1. **`Peri-LN` completely eliminated depth variance blow-up:** `cur` RMS flattened from `1.06 → 2.19 → 3.40` down to **`0.90 → 0.80 → 0.94`**, and `ffn` update RMS flattened from an `11.9×` spike (`0.36 → 4.21`) down to **`0.39 → 0.39 → 0.51`**.
2. **Deeper-layer `gdelta` contribution surged:** Zeroing L1/L2 `gdelta` rose from `+0.629 / +0.462` (`lat_ctrl_L3`) to **`+0.960..+1.244` (L1)** and **`+0.682..+0.786` (L2)**. Both `RWKV-7` `v_first` lerp gates (`0.38–0.52`) and `mHC` `dense_stream` (`~7–8%` L0 embedding retention at L2) remained actively utilized.
3. **New diagnostic finding:** Normalization asymmetry in `out_mix = peri_tree_norm(mix_out(prefix)) + mem_out` let `mem_out` grow in norm relative to the unit-RMS `peri_tree_norm` branch, shrinking direct `zero_tree` `ΔBPB` (`+1.29 → +0.04`). Balancing `tree` vs `mem_out` norms (true symmetric `Hymba` per-branch `RMSNorm`) and moving to Stage-4 bottlenecks (`Canon-ABCD` / `SiLU(ShortConv)`, negative eigenvalues $\beta \in (0, 2)$ with `bias=-1.1`, `ReLU^2` `1.5×` wider FFN + token-shift, separate fold rotors, and `MTP` + `SWA`) is the next frontier.
