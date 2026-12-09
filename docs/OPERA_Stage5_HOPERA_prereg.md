# Pre-Registered Experiment Plan — OPERA Stage 5: Hierarchical Dynamic-Chunked OPERA (`H-OPERA`) + Same-Step `Q ≠ K` `GDelta` (`5.69M` Iso-Param)

- **Date:** 2026-12-07
- **Status:** `CLOSED` (`Stage 5a Falsified — s5_qkv_ctrl_p16 regressed +0.0966 ID / +0.8781 4k OOD; s5_hopera_* regressed to 1.8600 / 1.8982 ID despite clean H-Net boundary learning`)
- **Branch / Code Base:** `depth-study` (Stage 4a closed in [OPERA_Stage4_Frontier_prereg.md](OPERA_Stage4_Frontier_prereg.md); Stage 5 Metal `gdelta_qkv` kernels, `ByteCodecBlock`, `chunk_mode`, `OperaDecoder` parity, and Muon routing implemented and verified via `python -m opera_lm.selftest` -> `ALL PASS`, `ctrl=7.19e-07`, `space=1.19e-06`, `hnet=1.22e-06`)
- **Dataset:** SimpleWiki bytes (`assets/corpus_bytes_T1024_a20000.pkl`, `T=1024`, byte vocab `259`, `L=3` main backbone layers)
- **Common Training Recipe:** `steps=3000`, `batch=8`, `seed=42`, `device=mps`, `optimizer='muon'` (`muon_lr=0.02`, `muon_include='fusion_gate'`, `muon_wd=0.01`; `'emb'/'gate'/'beta'/conv` routed to AdamW `lr=1e-3`, all `hmem_q/k/v/o` + `chunk_rq/rk/up/down` + `b_enc/b_dec` `q/k/v/o/ffn` projections routed to **Muon**), `aux_weight=0.0`, `aux_anneal_frac=0.5`, `block_mode='clean_split'`, `peri_ln=True`, `hmem_in_norm=True`, `hmem_tree_cond=True`, `tree_gate_init=0.5`, `sym_branch_scale=True`, `hmem_rule='gdelta_qkv'`, `hmem_conv=4`, `hmem_delta_p=16`, `hmem_v0_lerp=True`, `dense_stream='convex'`.
- **Iso-Parameter Reference Baselines:**
  - `lat2_rwkv_mhc_L3_p16` (`5,696,523` params): `1.6096 BPB` ID / `1.6934 BPB` `4k` OOD (`2049-4096`).
  - `s4_qgate_conv_p16` (`5,697,306` params): `1.6066 BPB` ID / `1.7165 BPB` `4k` OOD.
  - `s4_mtp4_swa_p16` (`5,696,523` inf. params): **`1.6044 BPB` ID** / **`1.6897 BPB` `4k` OOD** (with training-only `MTP-4 + SWA`).

---

## §1. Literature & Forensic Premise

Stage 4a forensic CPU X-rays established why homogeneous per-byte edits plateaued around `1.605–1.618 BPB`:
1. **Muon gate exclusion & zero-init starvation:** `EXCLUDE_SUBSTR` in [muon.py](../opera_lm/muon.py#L264) sent all `'gate'`/`'beta'` matrices to AdamW (`20×` smaller LR) behind zero-init LoRA bottlenecks, leaving Stage 3–4 gates near zero (`hmem_tree_gate` `std ≈ 0.02–0.04`, `hmem_q_gain ≈ 0.00`, `hmem_beta_gate` stuck below $\beta=1$). Stage 5 introduces dedicated Muon-routed `hmem_q` (`hmem_rule='gdelta_qkv'`), non-zero `tree_gate_init=0.5`, and symmetric `sym_branch_scale=True` (`peri_mem_norm` + `tree_branch_gain=1.0`).
2. **Shift-variant byte Fenwick Tree & `k_{t-1} -> v_t` byte memory:** Fixed dyadic byte intervals `(2i, 2i+1)` shift under any single-word insertion (`zero_ALL_tree = +0.10..+0.16 BPB`), while tied 1-byte `GDelta` overwrites `16×16` state every byte across predictable `MidWord` (`62.8%`, `1.20 BPB`) and `SpacePunct` (`20.4%`, `0.88 BPB`) regions, leaving `WordStart` (`16.9%`) stuck at `3.71 BPB`.

### Stage 5 Architecture (`Gated DeltaNet` + `SpaceByte` + `H-Net`)
1. **Same-Step `Q ≠ K` `Gated DeltaNet` (`arXiv:2412.06464`):**
   $$S_{\text{dec}} = a_t \odot S_{t-1}, \quad e_t = v_t - S_{\text{dec}} k_t, \quad S_t = S_{\text{dec}} + \beta_t e_t k_t^\top, \quad r_t = S_t q_t$$
   where $q_t, k_t$ receive 4-tap `causal_dwconv` + $\mathrm{SiLU}$ + $L_2$ normalization and independent Muon-trained projections (`hmem_q`, `hmem_k`, `hmem_v`).
2. **Hierarchical U-Net Byte-to-Chunk Codec (`H-OPERA` — *SpaceByte*, `arXiv:2404.14408`; *H-Net*, `arXiv:2507.07955`):**
   - **Byte Encoder `b_enc`** (`d_byte=192`, `1` `ByteCodecBlock`): causal `gdelta_qkv` (`H=16, P=16`) + `SwiGLU` (`ffn_b_dim=192`) at full byte resolution.
   - **Boundary Router:**
     - `'spacebyte'`: deterministic boundary $b_t = 1$ at `t=0` and non-word bytes (spaces, punctuation, control tokens).
     - `'hnet'`: cosine-dissimilarity boundary probability $p_t = \frac{1}{2}(1 - \cos(r_{q,t}, r_{k,t-1}))$, binary $b_t = \mathbb{I}[p_t \ge 0.5]$ ($b_0=1$), guided by the H-Net ratio loss toward target compression $N = 4.5$:
       $$\mathcal{L}_{\text{ratio}} = \frac{N}{N - 1}\Big((N - 1) F G + (1 - F)(1 - G)\Big), \quad w_{\text{ratio}} = 0.03$$
   - **Causal Pack (`Chunk`):** each byte `t` maps to `chunk_idx[t] = cumsum(b_t) - 1`; boundary vectors $x_{\text{enc}}[b_t=1]$ are projected `d_byte -> d_main=384` and fed to the `L=3` **Spinor Fenwick Tree + `gdelta_qkv`** backbone at ~`4.5×` compressed sequence length `M_max`.
   - **Causal EMA Smoothing & Dechunk + Byte Decoder `b_dec`:** for `'hnet'`, chunk outputs are EMA-smoothed $\bar{z}_m = p_m z_m + (1 - p_m)\bar{z}_{m-1}$, held causally at every byte $t$ via `gather(..., chunk_idx)` with straight-through confidence scaling $\mathrm{STE}(c_t)$, residual-added via `x_enc + chunk_down(z_tilde)`, and refined by `b_dec` (`d_byte=192`).

---

## §2. Pre-Registered Stage 5a Arms (`~5.69M`, strictly `<= 5.69M` total params)

| Arm | `chunk_mode` | Backbone (`d, L, H, P, ffn`) | Byte Codec (`d_b, H_b, P_b, ffn_b`) | Verified Params (`Δ vs 5,690,087`) | Causal / Decoder Parity (`selftest`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`s5_qkv_ctrl_p16`** | `'none'` | `320, 3, 61, 16, 320` | — | `5,655,411` (`-0.609%`) | `7.19e-07` (`PASS`) |
| **`s5_hopera_space_p16`** | `'spacebyte'` | `384, 3, 33, 16, 384` | `192, 16, 16, 192` | `5,681,139` (`-0.157%`) | `1.19e-06` (`PASS`) |
| **`s5_hopera_hnet_p16`** | `'hnet'` (`r=4.5`) | `384, 3, 32, 16, 384` | `192, 16, 16, 192` | `5,653,707` (`-0.639%`) | `1.22e-06` (`PASS`) |

### Binding Stage 5a Hypotheses & Evaluation Protocol
1. **`S5-H1` (Same-Step `Q ≠ K` + Unfrozen Muon/Branch Scale Control):** `s5_qkv_ctrl_p16` vs `lat2_rwkv_mhc_L3_p16` (`1.6096 ID / 1.6934 4k`) tests whether decoupled Muon-routed `Q ≠ K` `gdelta_qkv` + symmetric branch scaling + active `tree_gate_init=0.5` improves ID/OOD BPB on raw bytes.
2. **`S5-H2` (`H-OPERA` Structural Breakthrough):** `s5_hopera_hnet_p16` / `s5_hopera_space_p16` strictly beats homogeneous baselines (`lat2_rwkv_mhc_L3_p16` `1.6096`, `s4_mtp4_swa_p16` `1.6044` ID and `1.6897` `4k` OOD), while increasing Spinor Fenwick Tree utility (`zero_ALL_tree ΔBPB`) and reducing `WordStart` BPB in the post-training 4-doc CPU X-ray.
3. **Router Health Gate (`Re-plan if`):** Step-1000 `chunk stats` must maintain healthy dynamic compression (`0.08 <= F <= 0.45`, target `F ≈ 0.22`).

---

## §3. Logged Results (`SimpleWiki T=1024` ID + `236 × 4096` FineWeb/Pool OOD)

| Arm | Params | Val BPB (ID) | `Δ ID vs lat2` | `1-1024` BPB | `1025-2048` BPB | `2049-4096` BPB (`4k`) | `Δ 4k vs lat2` | Chunk `F` (`ratio`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `lat2_rwkv_mhc_L3_p16` | `5,696,523` | `1.6096` | `0.0000` | `1.9189` | `1.7173` | `1.6934` (`0.882×`) | `0.0000` | `1.000` (`1.00×`) | Stage 3b Anchor |
| **`s4_mtp4_swa_p16`** | `5,696,523` | **`1.6044`** | **`−0.0052`** | `1.9196` | **`1.7128`** | **`1.6897`** (`0.880×`) | **`−0.0037`** | `1.000` (`1.00×`) | Stage 4a Best |
| `s5_qkv_ctrl_p16` | `5,659,011` | `1.7062` | `+0.0966` | `2.6289` | `2.5809` | `2.5715` (`0.978×`) | `+0.8781` | `1.000` | Done (`34m`, `PPL 3.26`) |
| `s5_hopera_space_p16` | `5,685,459` | `1.8600` | `+0.2504` | `2.7993` | `2.7890` | `2.7805` (`0.993×`) | `+1.0871` | `0.193` (`5.17×`) | Done (`17m`, `PPL 3.63`) |
| `s5_hopera_hnet_p16` | `5,658,027` | `1.8982` | `+0.2886` | `2.8122` | `2.7752` | `2.7631` (`0.983×`) | `+1.0697` | `0.249` (`4.01×`) | Done (`19m`, `PPL 3.73`) |

---

## §4. 4-Doc CPU Forensic X-Ray & Root-Cause Findings (`4 × 512`-Byte `test_short` Docs)

### Pathway & Category Breakdown (`BPB`)

| Arm | `4-doc` Base | `zero_MAIN_tree` | `zero_MAIN_mem` | `zero_MAIN_all` | `WordStart` (`16.9%`) | `MidWord` (`62.8%`) | `SpacePunct` (`20.4%`) | `Repeat5g` (`13.5%`) | `Novel5g` (`86.5%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lat2_rwkv_mhc_L3_p16` | **`1.5578`** | `+0.1580` | `+3.0918` | — | **`3.711`** | **`1.197`** | **`0.884`** | **`1.377`** | **`1.586`** |
| `s4_mtp4_swa_p16` | `1.5878` | `+0.1993` | `+2.8538` | — | `3.726` | `1.227` | `0.927` | `1.406` | `1.616` |
| `s5_qkv_ctrl_p16` | `1.6861` | **`+0.5618`** | `+1.8896` | — | `3.832` | `1.347` | `0.953` | `1.664` | `1.690` |
| `s5_hopera_space_p16` | `1.7889` | `+0.2007` | `+0.1897` | `+1.9744` | `3.844` | `1.494` | `0.994` | `1.861` | `1.778` |
| `s5_hopera_hnet_p16` | `1.8594` | `+0.0918` | `+0.0389` | `+1.3275` | `3.937` | `1.569` | `1.033` | `1.932` | `1.848` |

### Key Conclusions
1. **`gdelta_qkv` (same-step write-then-read) + `sym_branch_scale` severely broke temporal associative recall & OOD generalization:** Even *unchunked* (`s5_qkv_ctrl_p16`), switching from lagged-key `gdelta` (`k_{t-1} -> v_t`, `q_t = k_t`, `H=82`) to same-step `gdelta_qkv` (`k_t -> v_t`, `q_t != k_t`, `H=61`) + `sym_branch_scale` dropped SimpleWiki ID by `+0.0966 BPB`, dropped `Repeat5g` by `+0.287 BPB` (`1.377 -> 1.664`), and caused FineWeb `4k` OOD to collapse by `+0.8781 BPB` (`1.6934 -> 2.5715`, `0.978x` vs `0.882x`). Allowing $r_t = S_t q_t$ to read the *just-written* $k_t \otimes v_t$ rank-1 term creates a local self-passthrough shortcut while `H: 82->61` (`-25.6%`) + `peri_mem_norm` throttles memory capacity (`zero_MAIN_mem: +3.09 -> +1.89`).
2. **`H-Net` router learned real morpheme boundaries cleanly without collapse:** On held-out Doc 0 (`F=0.229`, `4.38x`), boundaries aligned with subwords/morphemes (`lor| knew the| di|f|ficult| li|fe| of| a| mili|tary| man. He| wa|s| always| aga|inst| the|ir| dau|g|hters| marry`).
3. **Byte-level U-Net compression starved `MidWord` spelling AND `MAIN` memory:** Because `b_enc`/`b_dec` had only 1 block (`d_b=192, H_b=16`, also using `gdelta_qkv`) and the Main Backbone stalled for `~78%` of byte steps (`MidWord` +`0.30–0.37 BPB`), `s5_hopera_*` lost `+0.23 BPB` on `MidWord` alone and left `MAIN` memory nearly idle (`zero_MAIN_mem = +0.0389` in `hnet`).
