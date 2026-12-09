# OPERA-Spinor Architecture Exploration Ledger (Stages 0–3, `~5.69M` Iso-Param)

**Branch:** `depth-study` (`opera-lm`)  
**Reference Anchor (`gd_p8_h200`):** `5,690,087` params (`d=384, L=2, nb=96, H=200, P=8, gdelta + Fenwick spinor tree, rot='free', stream_conv=4, Muon+AdamW`).  
**9k Chinchilla Target (`assets/packed_bytes_T1024_all`):** `tf_rope_5m_best_pool_9k` (`5,523,715` params, `1.4296 BPB` ID / `0.9386 BPB` `4k` OOD) vs Stage-0 `gd_p8_h200_pool_9k` (`1.4367 BPB` ID / `0.8166 BPB` `4k` OOD).  
**Protocol (Stage 1a–3b):** `3,000` steps, `batch=8`, `T=1024`, SimpleWiki bytes, `seed=42`, `device='mps'`, `nan_skips=0` on every reported run. `4k` OOD evaluated via `experiments/eval_position.py` on `236` held-out documents (`× 4096` bytes) from `assets/packed_bytes_T1024_all.test.pkl`.

---

## 1. Complete 19-Arm Iso-Parameter Ledger

| Stage | Arm | Exact Params | `Δ` vs `5.69M` | SW ID BPB | `Δ` vs `1.6664` | `1–1024` OOD | `1025–2048` OOD | `2049–4096` OOD (`4k/1k`) | RMT PR (`320` or `384`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 0 | `gd_p8_h200` *(baseline)* | `5,690,087` | `0.000%` | `1.6664` | `0.0000` | `2.1962` | `2.0174` | `2.0022` (`0.912×`) | — |
| Stage 1a | `gd2_p16_h104` | `5,689,959` | `-0.002%` | `1.6703` | `+0.0040` | `2.0792` | `1.8561` | `1.8368` (`0.883×`, `−0.1654`) | — |
| Stage 1a | `gd2_p32_h53` | `5,685,275` | `-0.085%` | `1.6772` | `+0.0108` | **`1.9167`** | **`1.6468`** | **`1.6081`** (`0.839×`, `−0.3941`) | — |
| Stage 1a | `gd2_hconv4` | `5,695,555` | `+0.096%` | `1.6671` | `+0.0007` | `2.2037` | `2.0332` | `2.0185` (`0.916×`) | — |
| Stage 1a | `gd2_qgated` | `5,690,237` | `+0.003%` | `1.6784` | `+0.0120` | `2.2658` | `2.1206` | `2.1058` (`0.929×`) | — |
| Stage 1a | `gd2_L3_d320` | `5,698,691` | `+0.151%` | `1.6589` | `−0.0075` | `2.2491` | `2.1005` | `2.0895` (`0.929×`) | — |
| Stage 1a | `gd2_so3` | `5,687,207` | `-0.051%` | `1.6807` | `+0.0143` | `2.2888` | `2.1338` | `2.1201` (`0.926×`) | — |
| Stage 1a | `gd2_noaux` | `5,690,087` | `0.000%` | `1.6605` | `−0.0059` | `2.1555` | `2.0143` | `1.9988` (`0.927×`, `−0.0034`) | — |
| Stage 2 | `gd3_clean_split` | `5,689,319` | `-0.013%` | `1.6682` | `+0.0018` | `2.1878` | `2.0447` | `2.0350` (`0.930×`) | — |
| Stage 2 | `gd3_tree_cond` | `5,691,623` | `+0.027%` | `1.6640` | `−0.0023` | `2.1891` | `2.0450` | `2.0291` (`0.927×`) | — |
| Stage 2 | `gd3_headnorm_og` | `5,687,499` | `-0.045%` | `1.7039` | `+0.0376` | `2.4177` | `2.2894` | `2.2754` (`0.941×`) | — |
| Stage 2 | `gd3_logdecay_b2` | `5,690,487` | `+0.007%` | `1.6786` | `+0.0123` | `2.2917` | `2.1441` | `2.1328` (`0.931×`) | — |
| Stage 2 | `gd3_fenwick_attn` | `5,649,685` | `-0.710%` | `1.6868` | `+0.0204` | `2.2937` | `2.1464` | `2.1361` (`0.931×`) | — |
| Stage 3a | `lat_ctrl_L3` | `5,699,651` | `+0.168%` | `1.6323` | `−0.0341` | `2.1997` | `2.0456` | `2.0348` (`0.925×`) | `40.4 / 320` |
| Stage 3a | `lat_mem_L3` | `5,690,757` | `+0.012%` | `1.6344` | `−0.0320` | `2.1617` | `2.0138` | `1.9983` (`0.924×`) | `37.6 / 320` |
| Stage 3b | `lat2_peri_L3` | `5,678,474` | `-0.204%` | `1.6219` | `−0.0445` | `2.1824` | `2.0350` | `2.0230` (`0.927×`) | `50.7 / 320` |
| Stage 3b | `lat2_rwkv_mhc_L3_p8` | `5,684,307` | `-0.102%` | `1.6217` | `−0.0447` | `2.1494` | `2.0042` | `1.9918` (`0.927×`) | `50.7 / 320` |
| Stage 3b | `lat2_yoco_L3_p8` | `5,679,507` | `-0.186%` | `1.6230` | `−0.0434` | `2.1732` | `2.0170` | `2.0010` (`0.921×`) | **`53.8 / 320`** |
| **Stage 3b** | **`lat2_rwkv_mhc_L3_p16`** | `5,696,523` | `+0.113%` | **`1.6096`** | **`−0.0568`** | **`1.9189`** | **`1.7173`** | **`1.6934`** (`0.882×`) | `51.5 / 320` |

> **Milestone context:** At just `3,000` steps and `5.70M` params, `lat2_rwkv_mhc_L3_p16` (`1.6096 BPB`) already outperforms both `9,000`-step `9.48M`-param `dp4_d512_ann_9k` (`1.6152 BPB`) and `9.47M`-param `dp2_d720_ann_9k` (`1.6196 BPB`).

---

## 2. Diagnostic Summary Across the Three Post-Training CPU X-Rays

1. **Stage 1a/2 X-Ray (`gd_p8_h200_pool_9k`, `gd2_L3_d320`, `gd3_clean_split` — [OPERA_Lattice_prereg.md](OPERA_Lattice_prereg.md) §1):**
   - Coupled `Pre-LN` models suffered severe deep-layer starvation (`gd2_L3_d320` `zero_mem` dropped `13.7×`: `+2.4796 → +0.5524 → +0.1813` while `cur` RMS grew `1.01 → 1.65 → 2.38`).
   - `clean_split` woke up the Fenwick tree `3.5×` (`+0.4810 → +1.5806` on 4 docs), and combining `L=3 + clean_split + tree_cond + noaux` (`lat_ctrl_L3`) produced a `2.45×` super-additive jump (`−0.0341 BPB`), yet `lat_ctrl_L3` still suffered exponential stream blow-up (`cur` RMS `1.058 → 2.187 → 3.401`, `ffn` update RMS `0.355 → 0.894 → 4.213`).
2. **Stage 3b X-Ray (`lat2_peri_L3`, `lat2_rwkv_mhc_L3_p8`, `lat2_rwkv_mhc_L3_p16` — [OPERA_Lattice_prereg.md](OPERA_Lattice_prereg.md) §4):**
   - `Peri-LN` flattened stream RMS completely (`0.903 → 0.796 → 0.937`) and `ffn` update RMS (`0.393 → 0.390 → 0.506`), jumped L1/L2 `zero_mem` contribution `+48%`–`+70%` (`+0.629 → +0.960`..`+1.244`, `+0.462 → +0.682`..`+0.786`), and unlocked `2×` state rank (`P=16`, flipping `+0.0040` in `gd2_p16_h104` into `−0.0121 BPB` ID + `−0.3088 BPB` `4k` OOD).
   - **Remaining asymmetry discovered for Stage 4:** `peri_tree_norm` capped `mix_out(prefix)` to unit RMS while `mem_out` stayed unconstrained, shrinking direct `zero_tree ΔBPB` to `+0.013..+0.044` — motivating symmetric `Hymba` per-branch `RMSNorm` + `Log-Linear` Fenwick multi-scale readout alongside `KDA` channel decay, `Qwen` low-rank sigmoid output gating, `ReLU^2` + `Canon-C`, and `MTP + SWA` in Stage 4 ([OPERA_Stage4_Frontier_prereg.md](OPERA_Stage4_Frontier_prereg.md)).

---

## 3. Stages 4–5 & `OPERA-v10` Chinchilla `9k` Breakthrough (2026-12-07 – 2026-12-08)

| Stage | Arm | Params | Regime (`T=1024, b=8`) | ID BPB | `1–1024` OOD | `2049–4096` OOD (`4k/1k`) | `RMT PR` |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Stage 4a | `s4_mtp4_swa_p16` | `5,696,523` | SimpleWiki `3k` (padded) | **`1.6044`** | `1.9196` | **`1.6897`** (`0.880×`) | `63.6 / 320` |
| Stage 5a | `s5_qkv_ctrl_p16` / `s5_hopera_*` | `5.66–5.69M` | SimpleWiki `3k` (falsified) | `1.7062–1.8982` | `2.6289–2.8122` | `2.5715–2.7805` | — |
| Screen (`3k`) | `tf_rope_5m_muon_pool` | `5,523,715` | Packed pool `3k` | `1.7491` | `1.1234` | `1.2663` (`1.127×`) | — |
| Screen (`3k`) | `gd_p8_h200_pool` | `5,690,087` | Packed pool `3k` | `1.5879` | `0.9710` | `0.9179` (`0.945×`) | — |
| Stage 5b (`3k`) | `s5b_hopera_hnet_iso_pool` (`4.92×`) | `15,022,155` | Packed pool `3k` (`1.0×` FLOP) | `1.5740` | `0.9599` | `0.9052` (`0.943×`) | `60.8 / 256` |
| Control (`3k`) | `s4_mtp4_swa_p16_pool` | `5,696,523` | Packed pool `3k` | `1.5203` | `0.9253` | `0.8682` (`0.938×`) | **`72.8 / 320`** |
| **OPERA-v10 (`3k`)** | **`v10_sheaf_seq_p32_pool`** | `5,667,243` | Packed pool `3k` | **`1.5130`** | **`0.9204`** | **`0.8605`** (`0.935×`) | `64.4 / 320` |
| Chinchilla (`9k`) | `tf_rope_5m_best_pool_9k` (`RoPE+QKNorm+Muon`) | `5,523,715` | Packed pool `9k` (`73.7M` B) | `1.4296` | `0.8611` | `0.9386` (`1.090×`) | — |
| Chinchilla (`9k`) | `gd_p8_h200_pool_9k` (Stage-0 OPERA) | `5,690,087` | Packed pool `9k` (`73.7M` B) | `1.4367` | `0.8681` | `0.8166` (`0.941×`) | — |
| **OPERA-v10 (`9k`)** | **`v10_sheaf_seq_p32_pool_9k`** | `5,667,243` | Packed pool `9k` (`73.7M` B) | **`1.3738`** (**`−0.0558`**) | **`0.8295`** | **`0.7748`** (**`0.934×`**, **`−0.1638`**) | **`87.2 / 320`** |
| `OPERA-v11a` (`3k`) | `v11a_pericob_p32_pool` (`PeriCobNorm`) | `5,668,203` | Packed pool `3k` | `1.5122` (`−0.0008`) | `0.9172` | `0.8593` (`0.937×`) | `63.6 / 320` |
| `OPERA-v11b` (`3k`) | `v11b_logdecay_only_p32_pool` (`log_gated`, falsified) | `5,667,357` | Packed pool `3k` | `1.5204` (`+0.0074`) | `0.9240` | `0.8647` (`0.936×`) | `61.0 / 320` |
| **`OPERA-v11c` (`3k`)** | **`v11c_bytestem_only_p32_pool`** (`byte_stem_dim=112, H=37`) | **`5,681,187`** | Packed pool `3k` | **`1.5066`** (**`−0.0064`**) | `0.9179` | `0.8575` (`0.934×`) | `62.9 / 320` |
| **`OPERA-v11c` (`3k`)** | **`v11c_pericob_bytestem_p32_pool`** (`PeriCobNorm + stem`) | `5,682,147` | Packed pool `3k` | `1.5068` (`−0.0062`) | `0.9180` | **`0.8574`** (`0.934×`) | `62.8 / 320` |
| **`OPERA-v11c` (`9k`)** | **`v11c_bytestem_only_p32_pool_9k`** (`byte_stem_dim=112, H=37`) | **`5,681,187`** | Packed pool `9k` (`73.7M` B) | **`1.3698`** (**`−0.0598`** vs RoPE) | **`0.8279`** | **`0.7729`** (**`0.934×`**, **`−0.1657`** vs RoPE) | `86.9 / 320` |

## 4. Detailed Pre-Registrations
- Stage 1a: [OPERA_GDelta_v2_prereg.md](OPERA_GDelta_v2_prereg.md)
- Stage 2: [OPERA_GDelta_v3_Structural_prereg.md](OPERA_GDelta_v3_Structural_prereg.md)
- Stage 3a & 3b: [OPERA_Lattice_prereg.md](OPERA_Lattice_prereg.md)
- Stage 4 Frontier: [OPERA_Stage4_Frontier_prereg.md](OPERA_Stage4_Frontier_prereg.md)
- Stage 5 `H-OPERA`: [OPERA_Stage5_HOPERA_prereg.md](OPERA_Stage5_HOPERA_prereg.md)
- **OPERA-v10 Theoretical Revision:** [OPERA_v10_Theoretical_Revision_prereg.md](OPERA_v10_Theoretical_Revision_prereg.md)
- **OPERA-v11 Bottleneck Ablations:** [OPERA_v11_Bottleneck_Ablations_prereg.md](OPERA_v11_Bottleneck_Ablations_prereg.md)
