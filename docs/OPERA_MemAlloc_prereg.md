# OPERA Iso-Parameter `hmem_nb` Allocation & Saturation Study — Pre-registration (2026-12-06)

**Status: CLOSED (2026-12-06 — `MA-H1` PASS, `MA-H2` FAIL on ID / PASS on OOD, `MA-H3` COMPLETE).**
No `ma_*` arm has been trained prior to registration. Edits to gates after
results are visible are protocol violations and void the arm.

---

## 1. Premise (`docs/OPERA_MacroBlock_prereg.md`, `opera_lm/model.py`)

Across prior studies at `d=512, L=2, node_product='none', stream_conv=4`,
expanding holographic memory slots `hmem_nb` has been OPERA's single highest-
leverage scaling knob (`hmem_nb = 128 → 160 → 208`, cutting SimpleWiki `T=1024`
BPB from `~1.806 → 1.7956 → 1.7760` with zero saturation observed yet, while
`trim_fusion_gate=True` made `208` slots slightly faster than `160`).

At `mb_ctrl_57m` (`d=512, nb=128, hmem_nb=208, trim_fusion_gate=True`), `hmem`
consumes only `48.8%` (`2,773,668 / 5,681,321`) of total model parameters while
the Fenwick tree + stream FFN/projections consume `51.2%`. Furthermore, in
`docs/OPERA_MacroBlock_prereg.md`, decoupling mixing from the FFN via
`block_mode='split', ffn_type='swiglu'` (`mb_split_swiglu`) improved zero-shot
FineWeb `4k` OOD BPB by **`−0.1323 BPB`** (`2.5668` vs `2.6991`).

This study tests two orthogonal allocation questions anchored to `mb_ctrl_57m`:

1. **Iso-parameter memory-vs-tree allocation (`~5.68M` params):** Keeping total
   parameters tightly matched to `mb_ctrl_57m` (`5,681,321` ± `0.29%`), shift
   capacity from stream/tree width `d` (`512 → 448 → 384 → 320`) into
   holographic memory slots `hmem_nb` (`208 → 292 → 400 → 536`, memory share
   `48.8% → 60.1% → 70.3% → 78.8%`) to locate the inverted-U optimum where
   narrowing `d` begins to starve the tree/readout.
2. **Synergy with `split+SwiGLU` (`ma_d384_h384_split`):** Pair the `~68%`
   memory regime (`d=384, hmem_nb=384`) with `block_mode='split', ffn_type='swiglu',
   ffn_dim=448` at exact matched params (`5,677,513`, `−0.07%` vs `mb_ctrl_57m`)
   to test whether memory allocation + `split+SwiGLU` wins simultaneously on both
   SimpleWiki `T=1024` ID and FineWeb `4k` OOD.
3. **Unconstrained fixed-`d=512` saturation (`ma_d512_h320`):** Measure raw
   `hmem_nb=320` at fixed `d=512` (`7,174,281` params) to map the fixed-width
   saturation curve across `hmem_nb = 128 → 160 → 208 → 320`.

---

## 2. Protocol & Registered Arms (SimpleWiki bytes, `T=1024, 3,000 steps, batch=8, eval-cap=2048`)

All arms use the exact `repr_study.py` `_DP` byte protocol: `L=2`,
`head_mode='stream'`, `resid_mode='add'`, `resid_init_scale='auto'`,
`aux_anneal_frac=0.5`, `fold_impl='downsweep'`, `use_metal=True`,
`hmem_decay='gated'`, `node_product='none'`, `stream_conv=4`,
`trim_fusion_gate=True`, Muon `lr=0.02` / `muon_include='fusion_gate'` /
`muon_wd=0.01`, AdamW `max_lr=1e-3`, `warmup_steps=500`, cosine schedule on
`assets/corpus_bytes_T1024_a20000.pkl`.

| Arm | `d` / `nb` | `hmem_nb` | Extra flags | Total Params | `hmem` Params (%) | `hnb/nb` | MPS `ms/step` | Role |
|---|---|---|---|---:|---:|---:|---:|---|
| `mb_ctrl_57m` *(existing anchor, seeds 42 & 43 done)* | `512 / 128` | `208` | — | `5,681,321` | `2,773,668 (48.8%)` | `1.62×` | `230.8 (1.00×)` | Anchor (`1.7760 BPB` 2-seed mean; FineWeb 4k `2.6063`, `0.978×`) |
| `ma_d448_h292` | `448 / 112` | `292` | — | `5,664,881` (`-0.29%`) | `3,407,372 (60.1%)` | `2.61×` | `222.0 (0.96×)` | Iso-param `~60%` memory share |
| `ma_d384_h400` | `384 / 96` | `400` | — | `5,690,857` (`+0.17%`) | `4,001,572 (70.3%)` | `4.17×` | `213.6 (0.93×)` | Iso-param `~70%` memory share |
| `ma_d320_h536` | `320 / 80` | `536` | — | `5,672,793` (`-0.15%`) | `4,469,812 (78.8%)` | `6.70×` | `210.4 (0.91×)` | Iso-param `~79%` memory share (probes upper turning point) |
| `ma_d384_h384_split` | `384 / 96` | `384` | `block_mode='split', ffn_type='swiglu', ffn_dim=448` | `5,677,513` (`-0.07%`) | `3,841,540 (67.7%)` | `4.00×` | `222.0 (0.96×)` | High-memory + `split+SwiGLU` (ID + FineWeb OOD synergy) |
| `ma_d512_h320` | `512 / 128` | `320` | — | `7,174,281` (`+26.3%`) | `4,266,628 (59.5%)` | `2.50×` | `267.1 (1.16×)` | Fixed-`d=512` raw `hmem_nb` saturation check (`128→160→208→320`) |

---

## 3. Execution Stages & Binding Gates

1. **Stage 1 (Seed 42 screen):** Run all 5 new `ma_*` arms serially on MPS (`3,000` steps).
   Identify `BEST_COUPLED` (lowest SimpleWiki BPB among `ma_d448_h292`, `ma_d384_h400`,
   `ma_d320_h536`). *(If a second coupled arm is within `0.002` BPB of `BEST_COUPLED`,
   confirm it alongside `BEST_COUPLED` in Stage 2.)*
2. **Stage 2 (Seed 43 confirmation + 4k extrapolation & MI):** Run `--seed 43` on
   `BEST_COUPLED` and `ma_d384_h384_split` serially on MPS, then run
   `experiments/eval_position.py` (`--eval-len 4096 --train-len 1024 --batch 2`) on
   `mb_ctrl_57m`, all 5 `ma_*` arms, and `tf_rope_5m_lr3e3`, plus `experiments/mi_curve.py`
   (`--lmax 2048 --n-seqs 64`) on `mb_ctrl_57m`, `BEST_COUPLED`, and `ma_d384_h384_split`.

### Binding Gates

- **`MA-H1` (Iso-Parameter Allocation Optimum):**
  At least one coupled higher-memory iso-param arm (`ma_d448_h292`, `ma_d384_h400`, or
  `ma_d320_h536`) strictly beats `mb_ctrl_57m` (`1.7760 BPB` 2-seed mean) by **≥ `0.005` BPB**
  across paired seeds `42, 43`, at `≤ 5.70M` params, faster MPS step time (`< 1.00×`), and
  non-degrading FineWeb 4k ratio (`2049-4096 / 1-1024 ≤ 1.005×`).
- **`MA-H2` (High-Memory + `split+SwiGLU` Joint ID + OOD Gain):**
  `ma_d384_h384_split` (`5,677,513` params) beats `mb_ctrl_57m` (`1.7760`) on SimpleWiki
  `T=1024` across paired seeds `42, 43` **AND** beats `mb_ctrl_57m` (`2.6063 BPB`) on zero-shot
  FineWeb `2049-4096` (`< 2.6063 BPB`, with flat 4k ratio `≤ 1.005×`).
- **`MA-H3` (Saturation & Scaling Law Characterization):**
  Report the complete BPB-vs-memory-share curve (`48.8% → 60.1% → 70.3% → 78.8%`) and
  fixed-`d=512` saturation curve (`hmem_nb = 128 → 160 → 208 → 320`, comparing
  `mc_off` / `mb_base` / `mb_ctrl_57m` / `ma_d512_h320`) to establish the optimal
  `hmem_nb / nb` ratio for 10M+ scaling.

---

## 4. Recorded results (2026-12-06)

Artifacts:
- `runs_reprs/repr_summary.json`
- `runs_reprs/position_curve_memalloc.json` / `.png`
- `runs_reprs/mi_curve_mb_ctrl_57m_ma_d384_h400_ma_d384_h384_split.json`

### 4.1 Iso-Parameter Memory-vs-Tree Curve (`~5.68M` params, SimpleWiki bytes, `T=1024, 3,000 steps, batch=8`)

| Arm | `hmem` Share (`hnb/nb`) | Params | Seed 42 BPB | Seed 43 BPB | 2-Seed Mean | Δ vs `mb_ctrl_57m` | Mean Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `mb_ctrl_57m` *(anchor)* | `48.8%` (`1.62×`) | `5,681,321` | `1.7762` | `1.7758` | `1.7760` | — | `15.97m` (`1.00×`) |
| `ma_d448_h292` | `60.1%` (`2.61×`) | `5,664,881` | `1.7748` | — | — | `−0.0014` *(s42)* | `14.99m` (`0.94×`) |
| **`ma_d384_h400`** | **`70.3%` (`4.17×`)** | `5,690,857` | **`1.7694`** | `1.7626` | **`1.7660`** | **`−0.0100`** (`2/2` wins) | `13.94m` (`0.87×`) |
| `ma_d320_h536` | `78.8%` (`6.70×`) | `5,672,793` | `1.7704` | **`1.7623`** | `1.7663` | `−0.0097` (`2/2` wins) | **`13.40m` (`0.84×`)** |
| `ma_d384_h384_split` | `67.7%` (`4.00×`, split+SwiGLU) | `5,677,513` | `1.7885` | `1.7868` | `1.7876` | `+0.0116` | `14.20m` (`0.89×`) |

*(Baseline comparison: tuned `tf_rope_5m_lr3e3` `5,523,715` params scored `1.9192 / 1.9317` → `1.9255 BPB` in `20.3m`; `ma_d384_h400` beats RoPE by **`−0.1595 BPB`** while running `31%` faster on MPS.)*

### 4.2 Fixed-Width (`d=512, nb=128, L=2`) `hmem_nb` Saturation Curve (`Seed 42` + `Seed 43` where available)

| Arm | `hmem_nb` (`hnb/nb`) | Config difference | Params | Seed 42 BPB | Seed 43 BPB | Mean BPB | Runtime |
|---|---|---|---:|---:|---:|---:|---:|
| `mc_off` | `128` (`1.00×`) | `node_product='quaternion', stream_conv=0` | `4,873,225` | `1.8436` | `1.8296` | `1.8366` | `15.26m` |
| `stk_np_hebb160` | `160` (`1.25×`) | `node_product='none', stream_conv=0` | `5,299,785` | `1.8085` | `1.8054` | `1.8070` | `15.86m` |
| `mb_base` | `160` (`1.25×`) | `node_product='none', stream_conv=4` | `5,303,881` | `1.7956` | — | — | `16.29m` |
| `mb_ctrl_57m` | `208` (`1.62×`) | `+ trim_fusion_gate=True` | `5,681,321` | `1.7762` | `1.7758` | `1.7760` | `15.97m` |
| **`ma_d512_h320`** | **`320` (`2.50×`)** | `+ trim_fusion_gate=True` | `7,174,281` | **`1.7525`** | — | — | `17.04m` |

### 4.3 FineWeb `4k` Zero-Shot Extrapolation (`eval_position.py`, 236 docs, seed 42, MPS)

| Arm | `1-1024` | `1025-2048` (`2x/1x`) | `2049-4096` (`4x/1x`) |
|---|---:|---:|---:|
| `tf_rope_5m_lr3e3` | `2.7982` | `2.8066` (`1.003×`) | `2.8829` (`1.030×`) |
| `mb_ctrl_57m` | `2.6640` | `2.6127` (`0.981×`) | `2.6063` (`0.978×`) |
| `ma_d448_h292` | `2.6764` | `2.6200` (`0.979×`) | `2.6254` (`0.981×`) |
| **`ma_d384_h400`** | `2.6112` | **`2.5417`** (`0.973×`) | **`2.5470`** (**`0.975×`**) |
| `ma_d320_h536` | **`2.6032`** | `2.5466` (`0.978×`) | `2.5520` (`0.980×`) |
| `ma_d384_h384_split` | `2.6373` | `2.5607` (`0.971×`) | `2.5566` (**`0.969×`**) |
| `ma_d512_h320` | `2.6933` | `2.6346` (`0.978×`) | `2.6461` (`0.982×`) |

*(Note: `ma_d384_h400` beats BOTH `mb_ctrl_57m` (`2.6063`) and `mb_split_swiglu` (`2.5668`, from `OPERA_MacroBlock_prereg.md`) on zero-shot FineWeb `4k` while simultaneously achieving best SimpleWiki ID BPB `1.7660`.)*

### 4.4 Captured-MI Curve (`mi_curve.py`, 64 `test_long` docs, `m=32`, `lmax=2048`)

| Arm | `slope[16..1024]` | `I(128)` | `I(192)` | `I(1024)` | `I(2048)` | `growth x2 in-len` | `growth x2 extrap` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mb_ctrl_57m` | `0.091` | `15.530` | `15.870` | `15.603` | `15.203` | `0.994` | `0.974` |
| **`ma_d384_h400`** | **`0.107`** | **`15.766`** | **`16.057`** | **`15.736`** | **`15.431`** | `0.999` | `0.981` |
| `ma_d384_h384_split` | `0.090` | `14.855` | `15.155` | `15.345` | `15.154` | **`1.001`** | **`0.988`** |

### 4.5 Binding Gate Verdicts

- **`MA-H1`: PASS.** `ma_d384_h400` (`5,690,857` params, `70.3%` hmem, `hnb/nb = 4.17×`) beats `mb_ctrl_57m` (`1.7760`) by **`−0.0100 BPB`** (`≥ 0.005`) across paired seeds `42/43` (`1.7694 / 1.7626 → 1.7660`), runs **`12.7%` faster** (`13.94m` vs `15.97m`), improves FineWeb `4k` OOD by **`−0.0593 BPB`** (`2.5470` vs `2.6063`) with flat extrapolation (`0.975× ≤ 1.005×`), and increases `slope[16..1024]` (`0.107` vs `0.091`) and `I(2048)` (`+0.228 bits`). `ma_d320_h536` (`78.8%` hmem, `6.70×`) also passes (`1.7663` mean, `−0.0097 BPB`, `13.40m`), showing a broad optimum plateau across **`~70%–79%` memory share (`hnb/nb ≈ 4.0–6.7×`)**, with `ma_d384_h400` slightly ahead on SimpleWiki mean (`1.7660` vs `1.7663`) and FineWeb `4k` (`2.5470` vs `2.5520`).
- **`MA-H2`: FAIL on SimpleWiki ID (`+0.0116 BPB`), PASS on FineWeb `4k` OOD (`−0.0497 BPB`).** `ma_d384_h384_split` (`5,677,513` params) trailed `mb_ctrl_57m` on SimpleWiki (`1.7876` vs `1.7760`) and captured fewer bits overall in MI (`15.345` vs `15.603` at `l=1024`), while beating `mb_ctrl_57m` on FineWeb `4k` (`2.5566` vs `2.6063`, `0.969×`). Because coupled `ma_d384_h400` already outperformed `ma_d384_h384_split` on **both** SimpleWiki ID (`1.7660` vs `1.7876`) and FineWeb `4k` OOD (`2.5470` vs `2.5566`), shifting capacity into coupled `hmem_nb` dominates `split+SwiGLU` at `~5.7M`.
- **`MA-H3`: COMPLETE.**
  1. At matched `~5.68M` params (`L=2`), allocating `~70%` of parameters to `hmem` (`hnb/nb ≈ 4×`, `ma_d384_h400`) gives `−0.0100 BPB` ID, `−0.0593 BPB` FineWeb 4k OOD, and `−13%` runtime over `48.8%` (`hnb/nb = 1.62×`). Beyond `70%` (`78.8%`, `6.70×`), gains saturate (`1.7660 → 1.7663`, FineWeb `4k`: `2.5470 → 2.5520`).
  2. At fixed `d=512`, raw `hmem_nb=320` (`7.17M` params, `59.5%` hmem) drops SimpleWiki `T=1024` BPB to **`1.7525`** (`−0.0237 BPB` below `mb_ctrl_57m` at `17.04m`) — approaching prior `10.4M`-param `s2_d720_L2_np_hebb228_sc4` (`1.7418`) and `s2_d512_L4_np_hebb160_sc4` (`1.7468`) using `~31%` fewer parameters. Scaling rule for future `10M+` builds: set **`hmem_nb ≈ 4 × nb` (`~70%` memory share)** on the coupled flat stack rather than `hmem_nb ≈ nb`.

---

## Amendments log

- `2026-12-06`: Pre-registration opened prior to any `ma_*` training.
- `2026-12-06`: Stage 2 added `ma_d320_h536_s43` alongside `ma_d384_h400_s43` per the pre-registered `≤ 0.002 BPB` tie-breaker rule (`1.7704` vs `1.7694` on Seed 42). Study closed with all gate verdicts recorded cleanly.
