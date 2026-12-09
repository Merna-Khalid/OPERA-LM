# Pre-Registered Experiment Plan — OPERA Stage 4 Frontier Sweep (5.69M Iso-Param)

- **Date:** 2026-12-07
- **Status:** `CLOSED` (`Homogeneous byte plateau confirmed: 1.6044–1.6181 BPB; pivoting to Stage 5 H-OPERA`)
- **Branch / Code Base:** `depth-study` (Stage 0–3 ledger committed at `e06f310`; Stage 4 Frontier kernels/modules implemented and verified via `python -m opera_lm.selftest` -> `ALL PASS`, `dec=7.15e-07`)
- **Dataset:** Packed SimpleWiki bytes (`assets/packed_bytes_T1024_all.pkl`, `T=1024`, byte vocab `320`, `L=3`, `d_model=320`)
- **Common Training Recipe:** `steps=3000`, `batch=8`, `seed=42`, `device=mps`, `optimizer='muon'` (`muon_lr=0.02`, `muon_include='fusion_gate'`, `muon_wd=0.01`, AdamW `ffn_conv` / norms / gates / embeddings), `aux_weight=0.0`, `aux_anneal_frac=0.5`, `block_mode='clean_split'`, `peri_ln=True`, `hmem_in_norm=True`, `hmem_tree_cond=True`, `hmem_delta_p=16`, `hmem_v0_lerp=True`, `dense_stream='convex'` (`mHC`, `C=4`).
- **Iso-Parameter Reference Baseline (Stage 3b Champion):**
  - `lat2_rwkv_mhc_L3_p16` (`5,696,523` params): **`1.6096 BPB` SimpleWiki ID** (`-0.0568 BPB` vs Stage-1a `gd_p8_h200` `1.6664`), **`1.6934 BPB` `4k` OOD** (`2049-4096` bucket, `0.882x`, `-0.3088 BPB` vs `gd_p8_h200`).
  - Transformer RoPE 3k ID / 4k OOD baseline (`tf_rope_5m_best`): logged at `9,000` Chinchilla steps as `tf_rope_5m_best_pool_9k` (`1.4296 BPB` ID / `0.9386 BPB` `4k` OOD).

---

## §1. Literature-Grounded Hypotheses (Stage 4a Arms)

Stage 3b CPU X-ray on 4×512-byte docs showed `Peri-LN` flattened residual RMS (`1.06→2.19→3.40` down to `0.90→0.80→0.94`) and FFN update RMS (`0.36→4.21` down to `0.39→0.51`), jumping L1/L2 `zero_mem ΔBPB` (`+0.629/+0.462 → +0.960/+0.682`), while exposing a scale asymmetry between `peri_tree_norm`-normalized tree readouts (`zero_tree ΔBPB = +0.013..+0.039`) and unconstrained `mem_out` (`zero_mem ΔBPB = +2.66`).

Each Stage 4a arm isolates one coherent late-2024–2026 mechanism cluster at `~5.69M` total parameters (`±0.2%`) on top of `_S4_BASE`:

| Arm | Mechanism Cluster & Citations | Key Config Delta vs `lat2_rwkv_mhc_L3_p16` | Verified Params (`Δ vs 5,690,087`) | Primary Hypothesis |
| :--- | :--- | :--- | :--- | :--- |
| `s4_kda_neg_p16` | **KDA Per-Channel Decay + Negative Eigenvalues**<br>*Kimi Linear* (`arXiv:2510.26692`), *Grazzi et al.* (ICML 2025, `arXiv:2411.12537`) | `hmem_nb=80`, `hmem_kda_decay=True`, `hmem_delta_beta_max=2.0`, `hmem_beta_init_bias=-1.1` (`2*sigmoid(-1.1) ≈ 0.50`) | `5,680,587` (`-0.167%`) | Replacing scalar head decay (`H` timescales/layer) with low-rank diagonal key-channel decay `Diag(a_t)` (`H*P = 1280` timescales/layer) + `β ∈ (0, 2)` Householder reflections improves state-tracking and long-range byte selectivity at `1k–4k`. |
| `s4_qgate_conv_p16` | **Query-Dependent Sigmoid Output Gate + Head Q-Map + ShortConv**<br>*Qwen Gated Attention* (NeurIPS 2025 Best Paper, `arXiv:2505.06708`), *Gated DeltaNet* (`arXiv:2412.06464`), *Canon-B* (NeurIPS 2025) | `hmem_nb=77`, `hmem_conv=4`, `hmem_q_mode='head_map'` (`[H, P, P]`), `hmem_out_gate='lora_sigmoid'` (`2*sigmoid(...)`) | `5,697,306` (`+0.127%`) | Decoupling retrieval queries via per-head `head_map`, adding `SiLU(ShortConv-4)` local byte mixing (`Canon-B`), and gating memory outputs with low-rank `2*sigmoid` suppresses memory noise/massive activations. |
| `s4_loglin_hymba_p16` | **Fenwick Multi-Scale Log-Linear Readout + Symmetric Hymba Norm + Separate Fold Gate**<br>*Log-Linear Attention* (ICLR 2026, `arXiv:2506.04761`), *Hymba* (`arXiv:2411.13676`), *H-Net* (`arXiv:2507.07955`) | `hmem_nb=75`, `hymba_sym_norm=True` (`hmem_norm` + `peri_mem_norm`), `fenwick_loglin=True`, `fold_gate='separate'` | `5,680,755` (`-0.164%`) | Adaptive data-dependent weighting over `≤ log2(T)+1` Fenwick buckets + symmetric per-branch `RMSNorm` fixes the `tree`/`mem` norm asymmetry (`zero_tree +0.013..+0.039`) and boosts multi-scale / `4k` OOD readout. |
| `s4_relu2_canon_p16` | **2-Matrix `ReLU^2` FFN + `Canon-C` ShortConv**<br>*RWKV-7* (`arXiv:2503.14456`), *Nemotron-H* (`Primer`), *Canon Layers* (NeurIPS 2025) | `hmem_nb=79`, `ffn_type='relu2'`, `ffn_dim=552`, `ffn_conv=4` (`Canon-C`) | `5,694,099` (`+0.071%`) | Wider 2-matrix `ReLU^2` (`320→552→320`) + `Canon-C` (`SiLU(Conv1d-4)`) matches SwiGLU expressivity with sharper channel sparsity and local byte interactions at iso-params. |
| `s4_mtp4_swa_p16` | **Training-Only `MTP-4` + Uniform Tail `SWA`**<br>*Better & Faster LLM via MTP* (ICML 2024, `arXiv:2404.19737`), *Scaling Beyond Fixed Durations* (NeurIPS 2024, `arXiv:2405.15682`) | `hmem_nb=82`, `mtp_k=4`, `mtp_weight=0.3`, `swa_frac=0.20`, `swa_every=25` | `5,696,523` (`+0.113%` inference; `+308,160` training-only MTP-4 adapters = `+0` inference params) | Multi-token lookahead (`MTP-4`) prevents greedy 1-byte myopia and uniform tail `SWA` reduces final-step cosine variance with zero inference parameter overhead. |

---

## §2. Stage 4a Execution Schedule & Stage 4b Decision Rule

1. **Stage 4a Batch 1 (MPS, serial):** `s4_kda_neg_p16`, `s4_qgate_conv_p16`, `s4_loglin_hymba_p16` (`steps=3000`, `batch=8`, `seed=42`).
2. **Stage 4a Batch 2 (MPS, serial):** `s4_relu2_canon_p16`, `s4_mtp4_swa_p16` (`steps=3000`, `batch=8`, `seed=42`).
3. **Stage 4a `4k` OOD Evaluation (MPS, serial):** `experiments/eval_position.py` on `lat2_rwkv_mhc_L3_p16` + all 5 Stage 4a arms (`eval_len=4096`, `train_len=1024`, `batch=2`, `assets/packed_bytes_T1024_all.test.pkl`, output `runs_reprs/position_curve_s4a.json`).
4. **Stage 4b Combination Rule (`s4_frontier_stack_p16`):**
   - Replaced by **Stage 5 (`H-OPERA`)** pivot after Stage 4a results + forensic CPU X-ray confirmed a structural homogeneous-byte plateau (see §4).

---

## §3. Logged Results (`SimpleWiki T=1024` ID + `236 × 4096` FineWeb/Pool OOD)

| Arm | Params | Val BPB (ID) | `Δ ID vs lat2` | `1-1024` BPB | `1025-2048` BPB | `2049-4096` BPB (`4k`) | `Δ 4k vs lat2` | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `lat2_rwkv_mhc_L3_p16` | `5,696,523` | `1.6096` | `0.0000` | `1.9189` | `1.7173` | `1.6934` (`0.882×`) | `0.0000` | Stage 3b Baseline |
| `s4_kda_neg_p16` | `5,680,587` | `1.6175` | `+0.0079` | `2.0415` | `1.8533` | `1.8365` (`0.900×`) | `+0.1431` | Done (`30m`) |
| `s4_qgate_conv_p16` | `5,697,306` | `1.6066` | `−0.0030` | `1.9264` | `1.7369` | `1.7165` (`0.891×`) | `+0.0231` | Done (`38m`) |
| `s4_loglin_hymba_p16` | `5,680,755` | `1.6181` | `+0.0085` | `2.1398` | `1.9273` | `1.9074` (`0.891×`) | `+0.2140` | Done (`35m`) |
| `s4_relu2_canon_p16` | `5,694,099` | `1.6125` | `+0.0029` | `1.9570` | `1.7542` | `1.7330` (`0.886×`) | `+0.0396` | Done (`30m`) |
| **`s4_mtp4_swa_p16`** | `5,696,523` | **`1.6044`** | **`−0.0052`** | `1.9196` | **`1.7128`** | **`1.6897`** (`0.880×`) | **`−0.0037`** | Done (`33m`, RMT PR `63.6/320`) |

---

## §4. Forensic CPU X-Ray & Stage 4 Closure Verdict

While `s4_mtp4_swa_p16` (`1.6044 BPB` ID / `1.6897 BPB` `4k` OOD) and `s4_qgate_conv_p16` (`1.6066 BPB` ID) set new 3k iso-parameter marks, every homogeneous byte arm remained clustered in a `0.014 BPB` band (`1.6044–1.6181 BPB`). Weight inspection and per-byte error decomposition on held-out passages identified four concrete causes:

1. **`EXCLUDE_SUBSTR` + zero-init LoRA starvation:** In [muon.py](../opera_lm/muon.py#L264), every parameter matching `'gate'` or `'beta'` routed to AdamW (`lr=0.001`, 20× below Muon's `lr=0.02`), leaving `hmem_beta_gate` (`mean=-1.00`, `s4_kda_neg_p16` never reached $\beta > 1$), `hmem_q_gain` (`mean ≈ 0`, `q ≈ k`), `fll_level_gate` (`weight std=0.016–0.022`, `fll_out_gain=0.498`), and `hmem_tree_gate` (`std=0.021–0.045`) essentially frozen near initialization while surrendering `2–7` GDelta heads.
2. **Per-byte `WordStart` bottleneck (`3.71 BPB`):** Decomposition across byte roles on 4 held-out 512-byte docs showed `MidWord` (`62.8%`, `1.20 BPB`) and `SpacePunct` (`20.4%`, `0.88 BPB`) are relatively predictable, whereas `WordStart` (`16.9%` of bytes) averages `3.71 BPB` and moved only `-0.031 BPB` from `gd_p8_h200` (`3.742`) to `lat2_rwkv_mhc_L3_p16` (`3.711`). Meanwhile `corpus_bytes_T1024_a20000` (`mean_len=820.5`) delivers only `19.7M` real bytes in `3,000` steps.
3. **Shift-variant dyadic Fenwick Tree on raw bytes:** On uncompressed bytes, inserting a single 3-byte word shifts every `t mod 2^k` pairing across all 10 Fenwick levels, and `zero_ALL_tree` on `lat2_rwkv_mhc_L3_p16` / `s4_qgate_conv_p16` showed only `+0.1580` / `+0.1020 BPB` contribution vs `+3.09` / `+3.03 BPB` for `zero_ALL_mem`.
4. **Tied 1-byte bigram Delta rule (`q_t == k_t`, `k_{t-1} -> v_t`):** Writing and reading at raw byte frequency saturates `16×16` state rank every few words and prevents independent query/key routing (`hmem_q != hmem_k`).

Accordingly, rather than combining small homogeneous byte tweaks into `s4_frontier_stack_p16`, Stage 4 is closed and superseded by **Stage 5 (`H-OPERA`)**: a hierarchical byte-to-chunk U-Net (*SpaceByte* / *H-Net* dynamic chunking `arXiv:2507.07955`) wrapping the Spinor Fenwick Tree + Muon-routed same-step `Q ≠ K` `gdelta_qkv` (`arXiv:2412.06464`).
