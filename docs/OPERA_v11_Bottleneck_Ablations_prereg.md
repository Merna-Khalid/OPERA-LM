# Pre-Registered Experiment Plan — OPERA-v11 Literature-Verified Step-by-Step Bottleneck Ablations

- **Date:** 2026-12-08
- **Status:** `CLOSED (2026-12-09 — OPERA-v11 Byte-Ngram Stem Sets All-Time 9k Chinchilla Record: 1.3698 BPB ID [−0.0598 vs RoPE] & 0.7729 BPB 4k OOD [−0.1657 vs RoPE])`
- **Branch / Code Base:** `depth-study` (`opera-lm`)
- **Control Baseline (`OPERA-v10`, `3k` Packed Pool):** `v10_sheaf_seq_p32_pool` (`5,667,243` params, `d=320, L=3, H=38, P=32`, `1.5130 BPB` ID / `PPL 2.85`, `4k` OOD `0.9204 | 0.8833 | 0.8605 [0.935×]`).
- **Dataset & Training Recipe:** Unpadded Packed Pool (`assets/packed_bytes_T1024_all`, `T=1024`, byte vocab `259`, held-out eval `assets/packed_bytes_T1024_all.test.pkl`), `batch=8`, `steps=3000`, `seed=42`, `device=mps`, `save_every=600 --resume`, `optimizer='muon'` (`muon_lr=0.02`, `muon_include='fusion_gate'`, `muon_wd=0.01`), `aux_weight=0.0`, `aux_anneal_frac=0.5`, `mtp_k=4, mtp_weight=0.3`, `swa_frac=0.20, swa_every=25`.

---

## §1. Literature-Verified Bottleneck Diagnosis (Beyond `OPERA-v10` `9k`)

Forensic CPU decomposition on `v10_sheaf_seq_p32_pool_9k` (`1.3738 BPB` ID / `0.7748 BPB` `4k` OOD) revealed three structural bottlenecks, audited against 2024–2026 papers:

1. **Variance Hijacking Inside Shared `peri_tree_norm` (Hymba `arXiv:2411.13676`; OLMo 2 / Peri-LN `arXiv:2412.19665`):**
   - `sheaf_cob(x - prev_prefix)` (`RMS = 4.525`) and `mix_out(prefix)` (`RMS = 1.898`) sum *before* one shared `peri_tree_norm`, letting `sheaf_cob` occupy `85%` of output variance.
   - Note on `rot_free`: earlier `gd2_so3` showed constraining `rot_free` to unit norm regresses `+0.0143 BPB` ID / `+0.1179 BPB` `4k`, since `blockrms` normalizes nodes downstream and uses `rot_free` scale for slot allocation; therefore Step 1 cleanly isolates independent branch normalization (`PeriTreeNorm` + `PeriCobNorm`) with balanced `(6L)^{-1/2}` init.
2. **`75%` of `P=32` Heads Collapsing to `<= 4.2`-Byte Half-Lives (`85/114`) Under Additive `sigmoid` (`Gated DeltaNet` `arXiv:2412.06464`; `Mamba-2` `arXiv:2405.21060`):**
   - Additive `sigmoid(decay_logit + W_f u_t)` causes `SpacePunct` bytes to push slow-head logits negative (`a = 0.397 / 0.682 / 0.798`).
   - Bounded `2 * sigmoid` prevents boundary flushes across packed unrelated documents, whereas `hmem_decay='log_gated'` ($\exp(-\exp(A_{\log})\,\mathrm{softplus}(b_{\text{dt}} + W_f u_t))$) keeps normal spaces $\mathcal{O}(1)$ while remaining unbounded above for true document transitions (isolated cleanly at `hmem_delta_beta_max=1.0`, unlike `gd3_logdecay_b2`).
3. **`L0` Byte-Embedding Rank Bottleneck (`PR = 20.3 / 320`, within-head key `PR = 4.6 / 32`, `|cos| = 0.394`) (`BLT` `arXiv:2412.09871`; `Canon Layers` NeurIPS 2025; `Based` `arXiv:2402.18668`):**
   - Raw 256-byte Zipf embeddings confine `L0` to ~20 effective dimensions; linear `stream_conv=4` preserves this low-rank subspace (`cur_PR = 21.4`, `um_PR = 23.7`).
   - Hardware check (`hmem_kernel.py` `GDELTA_SUPPORTED_P = (4, 8, 16, 32)`) keeps uniform `P = 32` on the 32-lane SIMD warp, while a **Multi-Scale Causal Gated Byte-Ngram Stem** (`RMSNorm -> SiLU(DWConv_3(u)) * DWConv_5(v) -> PeriStemNorm(Linear)`, `byte_stem_dim=112`) lifts input feature rank nonlinearly over BLT's `3..5`-gram window at iso-parameters (`H: 38 -> 37`).

---

## §2. Pre-Registered Cumulative Ablation Staircase (`3,000` Steps, Packed Pool)

Promotion gate at Step $i \in \{1, 2\}$: **keep Step $i$ in the cumulative base if it improves Valid ID BPB by `>= 0.0010 BPB`, OR improves `4k` OOD (`2049-4096`) by `>= 0.0050 BPB` with ID regression `<= +0.0015 BPB`.**

| Step | Candidate Arm | Exact Params | Δ Params vs `v10` | Mechanism Isolated | Fallback if Prior Step Rejected |
|---|---|---:|---:|---|---|
| Control | `v10_sheaf_seq_p32_pool` | `5,667,243` | `0.000%` | `OPERA-v10` baseline (`H=38, P=32`) | — |
| **Step 1** | `v11a_pericob_p32_pool` | `5,668,203` | `+0.017%` | Separate `PeriTreeNorm` + `PeriCobNorm` (`+960` params) | — |
| **Step 2** | `v11b_logdecay_p32_pool` | `5,668,317` | `+0.019%` | `hmem_decay='log_gated'` (`+114` params, `beta_max=1.0`) | `v11b_logdecay_only_p32_pool` (`5,667,357`) |
| **Step 3** | `v11c_bytestem_p32_pool` | `5,682,258` | `+0.265%` | Multi-scale gated byte stem (`d_s=112, H=37`) | `v11c_pericob_bytestem_p32_pool` (`5,682,147`) / `v11c_log_bytestem_p32_pool` (`5,681,298`) / `v11c_bytestem_only_p32_pool` (`5,681,187`) |

All runs verified prior to execution via `python -m opera_lm.selftest` (`ALL PASS`, including causality, padding invariance, `OperaDecoder` parity `8.94e-07`, MPS Metal parity, `split_muon_params` routing with `'stem_conv'` in `EXCLUDE_SUBSTR`, and 3-step gradient flow) and `strict=True` backward-compatibility check on `v10_sheaf_seq_p32_pool`, `v10_sheaf_seq_p32_pool_9k`, and `s4_mtp4_swa_p16_pool`.

---

## §3. Logged Results & Forensic Diagnostics (`3,000` Steps, Packed Pool, Seed 42, MPS)

Artifacts:
- [repr_summary.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/repr_summary.json)
- [position_curve_v11_3k_pool.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/position_curve_v11_3k_pool.json) / `.png`

### 3.1 `3,000`-Step Cumulative & Single-Factor Results (`assets/packed_bytes_T1024_all.test.pkl`, `nan_skips = 0`)

| Step / Arm | Params | Mechanism Isolated | ID BPB (`PPL`) | `Δ` vs `v10` | `1–1024` | `1025–2048` | `2049–4096` (`4k/1k`) | `RMT PR` | Time |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Control `v10_sheaf_seq_p32_pool` | `5,667,243` | `OPERA-v10` (`H=38, P=32`) | `1.5130` (`2.8540`) | `0.0000` | `0.9204` | `0.8833` | `0.8605` (`0.935×`) | **`64.4 / 320`** | `39m` |
| Step 1 `v11a_pericob_p32_pool` | `5,668,203` | `+ PeriTreeNorm + PeriCobNorm` | `1.5122` (`2.8524`)* | `−0.0008` | **`0.9172`** | `0.8814` | `0.8593` (`0.937×`) | `63.6 / 320` | `36m` |
| Step 2 `v11b_logdecay_only_p32_pool` | `5,667,357` | `+ hmem_decay='log_gated'` | `1.5204` (`2.87`) | `+0.0074` | `0.9240` | `0.8864` | `0.8647` (`0.936×`) | `61.0 / 320` | `38m` |
| **Step 3 `v11c_bytestem_only_p32_pool`** | **`5,681,187`** | **`+ byte_stem_dim=112, H=37`** | **`1.5066`** (`2.84`) | **`−0.0064`** | `0.9179` | `0.8796` | `0.8575` (`0.934×`) | `62.9 / 320` | `38m` |
| **Step 3b `v11c_pericob_bytestem_p32_pool`** | `5,682,147` | `+ peri_cob_norm + byte_stem` | `1.5068` (`2.84`) | `−0.0062` | `0.9180` | **`0.8790`** | **`0.8574`** (`0.934×`) | `62.8 / 320` | `39m` |

\*`v11a` initial CLI run omitted `--test-pkl` (logging SimpleWiki `1.6821 BPB`); re-evaluated apples-to-apples via `compute_perplexity` on `assets/packed_bytes_T1024_all.test.pkl` (`1.5122 BPB`, `2.8524 PPL`) and normalized in `repr_summary.json` (`simplewiki_bpb` preserved). Because `−0.0008 BPB` sat narrowly below the `>= 0.0010` gate, Steps 2 & 3 ran on `v10`, followed by conditional Step 3b stacking both positive mechanisms (`v11c_pericob_bytestem_p32_pool`) once Step 3 passed (`1.5066 <= 1.5120`).

### 3.2 Unified CPU Forensic Verification (`4 × 512` Mechanistic + `24 × 1024` Long-Doc Probe)

| Arm | `PR emb -> stem` | `um_PR` `[L0, L1, L2]` | `head_k_PR` `/ 32` | `\|k_t · k_{t-32}\|` | `cob` Variance Share | `hl > 64 / > 256` | `24-doc total` | `WordStart` / `novel` / `rep33..256` |
|---|---|---|---|---|---|---|---:|---:|
| `v10_sheaf_seq_p32_pool` | `15.1 -> 15.1` | `[16.7, 45.3, 63.8]` | `[4.13, 11.60, 14.56]` | `[0.425, 0.281, 0.267]` | `83.0% / 69.2% / 59.5%` | `37 / 34` (`114`) | `1.6638` | `3.8939 / 1.7369 / 1.3858` |
| `v11a_pericob_p32_pool` | `15.2 -> 15.2` | `[16.6, 46.0, 63.3]` | `[4.18, 12.07, 14.97]` | `[0.421, 0.274, 0.255]` | **`59.5% / 49.4% / 46.2%`** | `37 / 35` (`114`) | `1.6587` | `3.8898 / 1.7333 / 1.3711` |
| `v11b_logdecay_only_p32_pool` | `15.1 -> 15.1` | `[17.2, 45.3, 61.8]` | **`[3.22, 9.97, 14.13]`** | **`[0.509, 0.312, 0.265]`** | `83.1% / 70.0% / 61.3%` | `42 / 37` (`114`) | `1.6697` | `3.8909 / 1.7477 / 1.3745` |
| **`v11c_bytestem_only_p32_pool`** | **`15.2 -> 18.7`** | **`[19.4, 54.7, 61.0]`** | `[5.05, 13.82, 13.07]` | `[0.388, 0.262, 0.299]` | `80.3% / 69.0% / 55.4%` | `39 / 35` (`111`) | **`1.6483`** | **`3.8561 / 1.7203 / 1.3703`** |
| `v11c_pericob_bytestem_p32_pool` | **`15.2 -> 18.7`** | **`[19.2, 55.3, 61.0]`** | **`[5.21, 14.11, 13.18]`** | **`[0.379, 0.255, 0.296]`** | **`53.5% / 46.7% / 44.0%`** | `39 / 36` (`111`) | `1.6539` | `3.8919 / 1.7254 / 1.3705` |

### 3.3 Key Scientific Conclusions
1. **Multi-Scale Gated Byte-Ngram Stem (`v11c`) works exactly as theory predicted (`BLT` + `Canon-B` + `Based`):** Even at the cost of `1` memory head (`H: 38 -> 37`), lifting `L0` post-stem subspace PR (`15.2 -> 18.7`) raises `L0/L1` memory input rank (`um_PR`: `16.7 -> 19.4`, `45.3 -> 54.7`) and within-head key rank (`4.13 -> 5.05`, `11.60 -> 13.82`), cutting key cosine overlap (`0.425 -> 0.388`) and delivering **`−0.0064 BPB` ID** (`1.5066`, new `3k` record), **`−0.0030 BPB` `4k` OOD** (`0.8575`, `0.934×`), and **`−0.0378 BPB` on `WordStart`** predictions (`24`-doc probe).
2. **`PeriTreeNorm + PeriCobNorm` (`v11a` / `v11c_pericob_bytestem`) is mildly beneficial and stack-compatible:** Independently normalizing `mix_out` and `sheaf_cob` eliminates the `83%` variance dominance (`-> 53.5% / 46.7% / 44.0%`), yields `−0.0008 BPB` ID / `−0.0012 BPB` `4k` standalone (`1.5122 / 0.8593`), and achieves the highest `L0/L1` key rank (`5.21 / 14.11`) and lowest `4k` OOD (`0.8574`, `0.934×`, ID `1.5068`) when combined with the byte stem.
3. **`log_gated` (`v11b`) is cleanly falsified (`+0.0074 BPB` ID, `+0.0042 BPB` `4k`):** While `log_gated` kept more heads at long half-lives (`hl>64`: `42` vs `37`), preventing `SpacePunct` resets degraded `L0/L1` key diversity (`head_k_PR`: `4.13 -> 3.22`, `|cos|`: `0.425 -> 0.509`). Fast space-triggered resets in additive `sigmoid` act as essential short-horizon morphological scratchpad erasers on byte streams.

---

## §4. `9,000`-Step Chinchilla Showdown (`v11c_bytestem_only_p32_pool_9k`, `73.7M` Unpadded Bytes)

Artifacts: [position_curve_v11_9k_pool.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/position_curve_v11_9k_pool.json) / `.png`

| Arm (`9k` Chinchilla) | Params | ID BPB (`PPL`) | `1025-2048` PPL | Pool `1–1024` | Pool `1025–2048` | Pool `2049–4096` (`4k/1k`) | `RMT PR` | Time (`nan`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tf_rope_5m_best_pool_9k` (`RoPE+QKNorm+Muon`) | `5,523,715` | `1.4296` (`2.69`) | `2.30` | `0.8611` | `0.8431` (`0.979×`) | `0.9386` (`1.090×`) | — | `62.7m` (`0`) |
| `gd_p8_h200_pool_9k` (Stage-0 OPERA) | `5,690,087` | `1.4367` (`2.71`) | `2.31` | `0.8681` | `0.8375` (`0.965×`) | `0.8166` (`0.941×`) | — | `70.6m` (`0`) |
| `v10_sheaf_seq_p32_pool_9k` (`OPERA-v10`) | `5,667,243` | `1.3738` (`2.59`) | `2.22` | `0.8295` | `0.7933` (`0.956×`) | `0.7748` (`0.934×`) | **`87.2 / 320`** | `107m` (`0`) |
| **`v11c_bytestem_only_p32_pool_9k`** (`OPERA-v11`) | **`5,681,187`** | **`1.3698`** (`2.58`) | **`2.21`** | **`0.8279`** | **`0.7900`** (`0.954×`) | **`0.7729`** (`0.934×`) | `86.9 / 320` | `113m` (`0`) |

- **Margins of `v11c_bytestem_only_p32_pool_9k`:**
  - vs `OPERA-v10`: **`−0.0040 BPB` ID**, `−0.0033 BPB` at `1025–2048`, `−0.0019 BPB` at `2049–4096`, `L0` tree energy bounded `[0.978 .. 2.443]`.
  - vs `RoPE + QK-Norm + Muon`: **`−0.0598 BPB` ID**, **`−0.1657 BPB` at `4k` OOD** (`0.7729` vs `0.9386 BPB`).

### 4.1 `9k` Held-Out Copy-Lag, Byte-Role & Mechanistic Probe (`test_long[:24]`)

| Arm (`9k`) | `total` | `rep<=32` | `rep33..256` | `rep257..1024` | `novel` | `WordStart` | `MidWord` | `SpacePunct` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tf_rope_5m_best_pool_9k` | `1.5919` | `1.6403` | `1.3027` | `1.5190` | `1.6674` | `3.8388` | `1.2096` | `0.9289` |
| `gd_p8_h200_pool_9k` | `1.5783` | `1.6723` | `1.3432` | `1.5332` | `1.6363` | `3.8317` | `1.1974` | `0.9056` |
| `v10_sheaf_seq_p32_pool_9k` | `1.5319` | `1.5663` | `1.2855` | `1.4617` | `1.5972` | `3.7439` | `1.1589` | `0.8689` |
| **`v11c_bytestem_only_p32_pool_9k`** | **`1.5192`** | **`1.5489`** | **`1.2605`** | **`1.4557`** | **`1.5871`** | **`3.7242`** | **`1.1475`** | **`0.8578`** |

- `v10_9k -> v11c_9k` mechanistic shifts (`4 × 512` probe): `PR emb -> stem` `15.2 -> 18.9`, `um_PR` `[17.5, 52.6, 69.5] -> [20.3, 60.4, 68.9]`, `head_k_PR` `[4.20, 12.17, 15.85] -> [5.25, 14.30, 14.63]`, `|k_t · k_{t-32}|` `[0.4221, 0.2694, 0.2469] -> [0.3810, 0.2540, 0.2787]`, `hl > 64 / > 256`: `36 / 31 (114) -> 38 / 34 (111)`.

