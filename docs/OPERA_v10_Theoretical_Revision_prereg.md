# Pre-Registered Experiment Plan — OPERA-v10 Theoretical Revision (`3k` Packed-Pool Screen → `9k` Chinchilla Showdown)

- **Date:** 2026-12-08
- **Status:** `CLOSED (2026-12-08 — PASS on BOTH In-Length ID [−0.0558 BPB vs Muon+RoPE] AND 4k OOD [−0.1638 BPB vs Muon+RoPE])`**
- **Branch / Code Base:** `depth-study` (`opera-lm`)
- **Dataset:** Unpadded Packed Pool (`assets/packed_bytes_T1024_all`, `242 MB`, `T=1024`, byte vocab `259`; held-out eval `assets/packed_bytes_T1024_all.test.pkl`)
- **Common Training Recipe:** `batch=8`, `seed=42`, `device=mps`, `optimizer='muon'` (`muon_lr=0.02`, `muon_include='fusion_gate'`, `muon_wd=0.01`; norms/convs/gates/embeddings in AdamW `lr=1e-3`), `aux_weight=0.0`, `aux_anneal_frac=0.5`, `pe_mode='none'`, `fold_mode='left'`, `rot_mode='free'`, `head_mode='stream'`, `resid_mode='add'`, `resid_init_scale='auto'`, `fold_impl='downsweep'`, `hmem_decay='gated'`, `node_product='none'`, `stream_conv=4`, `trim_fusion_gate=True`, `mtp_k=4`, `mtp_weight=0.3`, `swa_frac=0.20`, `swa_every=25`.

---

## §1. Theoretical Diagnosis Behind `OPERA-v10`

Post-training CPU decomposition on `24 × 1024`-byte held-out documents (`24,552` predictions) between `9,000`-step Chinchilla `gd_p8_h200_pool_9k` (`1.4367 BPB`) and `tf_rope_5m_best_pool_9k` (`1.4296 BPB`) revealed **why** earlier `~5.7M` tweaks plateaued:

| Regime (`24,552` preds) | Share | `gd_p8_h200_pool_9k` | `tf_rope_5m_best_pool_9k` | `Δ (OPERA − RoPE)` |
|---|---:|---:|---:|---:|
| **`novel_4g` (grammar / composition)** | `66.6%` | **`1.9750 BPB`** | `2.0248 BPB` | **`−0.0498 BPB` (OPERA leads)** |
| `rep_4g` lag `<= 32` bytes | `3.4%` | `0.4352` | **`0.3679`** | `+0.0673` |
| `rep_4g` lag `33..256` bytes | `21.6%` | `0.4741` | **`0.3501`** | **`+0.1239`** |
| `rep_4g` lag `257..1024` bytes | `8.4%` | `1.0818` | **`0.8894`** | **`+0.1925`** |

`OPERA-Spinor` loses its `-0.0498 BPB` language-modeling lead solely on **exact multi-byte in-context retrieval (`rep_4g`) at lags `33..1024` bytes**, traced to three structural bottlenecks in `s4_mtp4_swa_p16` (`5,696,523` params):
1. **Parallel wiring & starved Layer-0 tree conditioning (`hmem_tree_gate rms = 0.026–0.041`):** Layer-0 `GDelta` (`33%` of model state) hashes keys from only `stream_conv=4` bytes without seeing multi-scale Fenwick context.
2. **Rank-$P$ Householder collision (`1/P` per byte write):** Parameter cost `3·d·(H·P)` depends only on `D = H·P`, whereas associative memory capacity `H·P^2 = D·P` doubles when moving `P=16 -> P=32` at matched `D`.
3. **Byte-rate overwriting (`63%` `MidWord` bytes writing with `sigmoid(beta) ≈ 0.50`)** & static `80`-wire Fenwick compose with zero cross-block mixing or sheaf coboundary surprise.

---

## §2. Pre-Registered Packed-Pool Screen Arms (`3,000` Steps, `24.6M` Unpadded Bytes)

Reference `3k` packed-pool anchors already on record:
- `tf_rope_5m_muon_pool` (`5,523,715` params): `1.7491 BPB` ID / `1.2663 BPB` `4k` OOD (`20.6m`).
- `gd_p8_h200_pool` (`5,690,087` params): `1.5879 BPB` ID / `0.9179 BPB` `4k` OOD (`24.3m`).

| Arm | Revision | Core Architecture (`L=3`) | Inference Params | GDelta State Floats |
|---|---|---|---|---:|
| **`s4_mtp4_swa_p16_pool`** | **Control** | `clean_split`, `d=320, ffn=320`, parallel `Tree || GDelta(H=82, P=16)`, `MTP-4+SWA` | `5,696,523` | `62,976` |
| **`v10_sheaf_seq_p32_pool`** | **Revision A** (`block_mode='sheaf_seq'`) | Sequential **Fenwick+SheafCoboundary Frame** $\to$ `GDelta(H=38, P=32, hmem_conv=4)` $\to$ `PeriLN SwiGLU`, `MTP-4+SWA` | `5,667,243` (`-0.40%`) | **`116,736`** (`1.85×`) |
| **`s5b_hopera_hnet_iso_pool`** | **Revision B** (`H-OPERA` v2 Iso-FLOP) | `2+2` signed lagged `gdelta` byte codec (`d_b=256, H_b=28, P_b=16`) $\to$ H-Net router (`r=4.5`) $\to$ `d=512, H=108, P=16`, `MTP-4+SWA` | `15,022,155` (`~1.0×` iso-FLOP) | `82,944` (chunk) + `14,336×2` (codec) |

### Revision A Layer Equations (`block_mode='sheaf_seq'`)
For input stream $c^{(l)}$ and pre-normed input $x^{(l)} = \mathrm{TreeInNorm}_l(c^{(l)})$:
1. **Fenwick Frame + Sheaf Coboundary:**
   $$\tilde{p}^{(l)}_t = \mathrm{FenwickFold}_l(x^{(l)})_t, \qquad u_{\text{frame}, t}^{(l)} = \mathrm{PeriTreeNorm}_l\!\big(W_{\text{mix}}^{(l)}\tilde{p}^{(l)}_t + W_{\text{cob}}^{(l)}(x^{(l)}_t - \tilde{p}^{(l)}_{t-1})\big), \qquad x_{\text{frame}}^{(l)} = c^{(l)} + u_{\text{frame}}^{(l)}$$
2. **Sequential `P=32` `GDelta` Fiber:**
   $$u_{\text{mem}}^{(l)} = \mathrm{PeriMixNorm}_l\!\big(\mathrm{GDelta}_{H=38, P=32, K=4}^{(l)}(\mathrm{HMemFrameNorm}_l(x_{\text{frame}}^{(l)}))\big), \qquad x_{\text{post}}^{(l)} = x_{\text{frame}}^{(l)} + u_{\text{mem}}^{(l)}$$
3. **`Peri-LN` `SwiGLU` FFN:**
   $$c^{(l+1)} = x_{\text{post}}^{(l)} + \mathrm{PeriFFNNorm}_l\!\big(\mathrm{SwiGLU}_l(\mathrm{FFNNorm}_l(x_{\text{post}}^{(l)}))\big)$$
   All residual exit `Peri-LN` scales initialize to $(3L)^{-1/2}$.

---

## §3. Promotion Rule to `9,000`-Step Chinchilla Showdown (`_pool_9k`)

1. Run `s4_mtp4_swa_p16_pool`, `v10_sheaf_seq_p32_pool`, and `s5b_hopera_hnet_iso_pool` serially for `3,000` steps on `assets/packed_bytes_T1024_all` (`batch=8`), then evaluate `4k` OOD (`runs_reprs/position_curve_v10_3k_pool.json`) + `rep_4g` vs `novel_4g` error breakdown.
2. Promote the lower-ID-BPB `~5.7M` iso-parameter winner (`v10_sheaf_seq_p32_pool_9k` or `s4_mtp4_swa_p16_pool_9k`) to **`9,000` steps** directly against `tf_rope_5m_best_pool_9k` (**`1.4296 BPB` ID / `0.9386 BPB` `4k` OOD**) and `gd_p8_h200_pool_9k` (**`1.4367 BPB` ID / `0.8166 BPB` `4k` OOD**).
3. Gate passes if the promoted `9k` arm beats `tf_rope_5m_best_pool_9k` (`1.4296 BPB`) on ID AND beats `RoPE` (`0.9386 BPB`, flat `<= 1.005×`) on `4k` OOD.

---

## §4. Logged Results & Forensic Diagnosis (2026-12-08)

Artifacts:
- [repr_summary.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/repr_summary.json)
- [position_curve_v10_3k_pool.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/position_curve_v10_3k_pool.json) / `.png`
- [position_curve_v10_9k_pool.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/position_curve_v10_9k_pool.json) / `.png`

### 4.1 `3,000`-Step Packed-Pool Screen (`24.6M` Unpadded Bytes, `batch=8`, Seed 42, MPS)

| Arm (`3k` Pool) | Params | Val BPB (ID, PPL) | `1-1024` Pool | `1025-2048` Pool | `2049-4096` (`4k/1k`) | `1025-2048` PPL | `RMT PR` | Time (`nan`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tf_rope_5m_muon_pool` | `5,523,715` | `1.7491` (`3.36`) | `1.1234` | `1.1485` | `1.2663` (`1.127×`) | — | — | `20.6m` (`0`) |
| `gd_p8_h200_pool` | `5,690,087` | `1.5879` (`3.01`) | `0.9710` | `0.9415` | `0.9179` (`0.945×`) | — | — | `24.3m` (`0`) |
| `s5b_hopera_hnet_iso_pool` (`F=0.203`, `4.92×`) | `15,022,155` | `1.5740` (`2.98`) | `0.9599` | `0.9271` | `0.9052` (`0.943×`) | `2.49` (`0.84×`) | `60.8/256` | `36m` (`0`) |
| `s4_mtp4_swa_p16_pool` | `5,696,523` | `1.5203` (`2.87`) | `0.9253` | `0.8878` | `0.8682` (`0.938×`) | `2.42` (`0.84×`) | **`72.8/320`** | `32m` (`0`) |
| **`v10_sheaf_seq_p32_pool`** (`OPERA-v10`) | **`5,667,243`** | **`1.5130`** (`2.85`) | **`0.9204`** | **`0.8833`** | **`0.8605`** (**`0.935×`**) | **`2.40`** (`0.84×`) | `64.4/320` | `39m` (`0`) |

**`3k` Copy-Lag vs Novel X-Ray (`24 × 1024`-byte held-out docs):**
- `tf_rope_5m_muon_pool`: `tot=1.8150 | rep<=32=0.9332 | rep33..256=0.9299 | rep257..1024=1.5078 | novel=2.1810`
- `gd_p8_h200_pool`: `tot=1.6598 | rep<=32=0.5286 | rep33..256=0.5645 | rep257..1024=1.1986 | novel=2.1263`
- `s5b_hopera_hnet_iso_pool`: `tot=1.6453 | rep<=32=0.5039 | rep33..256=0.5294 | rep257..1024=1.1513 | novel=2.1227`
- `s4_mtp4_swa_p16_pool`: `tot=1.5948 | rep<=32=0.4510 | rep33..256=0.4769 | rep257..1024=1.0983 | novel=2.0731`
- **`v10_sheaf_seq_p32_pool`**: `tot=1.5818 | rep<=32=0.3973 | rep33..256=0.4409 | rep257..1024=1.0389 | novel=2.0752`

### 4.2 `9,000`-Step Chinchilla Showdown (`73.7M` Unpadded Bytes, `batch=8`, Seed 42, MPS)

| Arm (`9k` Chinchilla) | Params | Val BPB (ID, PPL) | `1025-2048` PPL | Pool `1-1024` | Pool `1025-2048` | Pool `2049-4096` (`4k/1k`) | `RMT PR` | Time (`nan`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tf_rope_5m_best_pool_9k` (`RoPE+QKNorm+Muon`) | `5,523,715` | `1.4296` (`2.69`) | `2.30` | `0.8611` | `0.8431` (`0.979×`) | `0.9386` (`1.090×`) | — | `62.7m` (`0`) |
| `gd_p8_h200_pool_9k` (Stage-0 OPERA) | `5,690,087` | `1.4367` (`2.71`) | `2.31` | `0.8681` | `0.8375` (`0.965×`) | `0.8166` (`0.941×`) | — | `70.6m` (`0`) |
| **`v10_sheaf_seq_p32_pool_9k`** (`OPERA-v10`) | **`5,667,243`** | **`1.3738`** (`2.59`, **`−0.0558`** vs RoPE) | **`2.22`** (`0.86×`) | **`0.8295`** | **`0.7933`** (`0.956×`) | **`0.7748`** (**`0.934×`**, **`−0.1638`** vs RoPE) | **`87.2/320`** | `107m` (`0`) |

### 4.3 Post-`9k` Forensic X-Ray & Remaining Bottlenecks (`24 × 1024`-Byte & `4 × 512`-Byte Probes)

- **`9k` Copy-Lag / Byte-Role / Position (`24 × 1024` held-out docs):**
  - `tf_rope_5m_best_pool_9k` (`1.5144`): `rep<=32=0.3679 | rep33..256=0.3501 | rep257..1024=0.8894 | novel=2.0248` | `WordStart=3.5501 | MidWord=1.2218 | SpacePunct=0.8222`
  - `gd_p8_h200_pool_9k` (`1.5264`): `rep<=32=0.4352 | rep33..256=0.4741 | rep257..1024=1.0818 | novel=1.9750` | `WordStart=3.5554 | MidWord=1.2439 | SpacePunct=0.8143`
  - **`v10_sheaf_seq_p32_pool_9k` (`1.4601`)**: **`rep<=32=0.3575`** (beats RoPE!) | `rep33..256=0.3812` (closed `75%` of gap: `+0.1239 -> +0.0311`) | `rep257..1024=0.9077` (closed `90.5%` of gap: `+0.1925 -> +0.0183`) | **`novel=1.9312`** (`−0.0936` vs RoPE!) | **`WordStart=3.4817 | MidWord=1.1767 | SpacePunct=0.7551`**
- **Sublayer Ablations (`4 × 512` docs, base `1.3444 BPB`):**
  - `zero_ALL_mem = +3.2762 BPB` (`L0 +1.4578, L1 +0.4295, L2 +0.6499`)
  - `zero_ALL_tree_and_cob = +1.3543 BPB` (`zero_ALL_sheaf_cob = +0.2259` [`L0 +0.0820`], `zero_ALL_mix_out = +0.0947`)
  - `zero_ALL_ffn = +1.0156 BPB` (`L0 +0.1702, L1 +0.2127, L2 +0.2824`)
- **Stream Health & Residual Bottlenecks:**
  1. Stream RMS stays flat (`0.827 → 0.701 → 0.882`), `dense_stream` weights `[0.116, 0.884]` / `[0.165, 0.033, 0.803]`.
  2. **Residual Bottleneck #1 — `L0` Key Overlap:** Off-diagonal `mean(|k_t · k_s|) = 0.4115` in `L0` (`0.2474` in `L1`, `0.2310` in `L2` vs random `0.141`), explaining the remaining `+0.031 BPB` gap at `rep 33..256`.
  3. **Residual Bottleneck #2 — `L0` Fenwick Node Energy & Branch Ratio:** `L0` pre-norm node energy grows `2.27 → 5.44` across `9k` steps (`mix_out` RMS `1.90`, `cob` RMS `4.53`) while `peri_tree_norm` squashes `frame_u` RMS (`0.24–0.29`) vs `mem_u` (`0.45–0.84`).
  4. **Residual Bottleneck #3 — `>256`-Lag Verbatim Recall:** Average `lambda = 0.791 / 0.828 / 0.860`, leaving a tiny `+0.0183 BPB` edge to full KV attention at `257..1024` lags (more than offset by `−0.0936 BPB` on `novel` and `−0.1638 BPB` at `4k` OOD).
