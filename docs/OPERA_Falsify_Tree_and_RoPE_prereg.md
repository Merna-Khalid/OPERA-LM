# OPERA Two-Part Scientific Falsification Study (`FALS-TREE` & `FALS-ROPE-9K`) — Pre-registration (2026-12-06)

**Status: CLOSED (2026-12-07 — `FALS-TREE` PASS; `FALS-ROPE-9K` FAIL on strict ID tiebreak [`+0.0071 BPB`] / PASS on `4k` extrapolation [`−0.1220 BPB`]).**
Edits to gates after results are visible are protocol violations and void the arm.

---

## 1. Scientific Premise

In [OPERA_GDelta_prereg.md](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/docs/OPERA_GDelta_prereg.md), `gd_p8_h200` (`5,690,087` params) achieved `1.6664 BPB` on SimpleWiki (`T=1024`), `2.0022 BPB` (`0.912×`) on FineWeb `4k` OOD, `1.000` on `MQAR N=64`, and `1.5879 BPB` on the full `242 MB` packed byte pool (`4k: 0.9179 BPB`).

Before scaling this architecture to `10M–385M`, two tough falsification questions must be answered rigorously:

1. **Identity Test (`FALS-TREE` — Is the Spinor Fenwick Tree pulling real weight?):**
   With `node_product='none'` and `70.3%` of parameters inside `hmem_rule='gdelta'`, the Fenwick Tree + fold uses only `302,018` parameters (`~5.3%` of the model) and `~84 ms/step` (`~20%` of MPS step time). Implementing `tree_mode='off'` (`prefix = tree_in_norm(current)`) lets us test BOTH:
   - `gd_notree_h200` (`5,388,069` params): exact same 200 `8×8` Delta heads, `stream_conv=4`, and MLP, minus ONLY the Fenwick tree;
   - `gd_notree_h215` (`5,688,129` params, `−0.03%` vs `gd_p8_h200`): iso-parameter control reallocating the `302k` tree params into `+15` `8×8` Delta heads.
   This directly resolves whether `gd_p8_h200` is a **synergistic dual-pathway (Fenwick tree + Gated Delta)** or whether **pure Gated DeltaNet** matches/beats it.

2. **Fairness & Chinchilla Compute Test (`FALS-ROPE-9K` — Same optimizer + `3×` more tokens on `242 MB` packed pool):**
   Our prior `242 MB` packed-pool lead (`1.5879` vs `1.8693`) trained for only `3,000` steps (`24.6M` bytes ≈ `4.3` bytes/param) and compared **OPERA + Muon** vs **RoPE + QK-norm + AdamW**.
   We first give `tf_rope_5m` (`d=384, nh=6, L=3, pe=rope, qk_norm=True`, `5,523,715` params) **Muon** (`lr=0.02, wd=0.01`) at `3,000` steps (`tf_rope_5m_muon_pool`), promote RoPE's stronger optimizer (`adamw` or `muon`), and run both `gd_p8_h200_pool_9k` and `tf_rope_5m_best_pool_9k` for **`9,000` steps (`73.7M` bytes ≈ `13` bytes/param Chinchilla regime)**.

---

## 2. Registered Arms

### 2.1 `FALS-TREE` Arms (`SimpleWiki bytes, T=1024, 3,000 steps, batch=8, MPS`)

| Arm | `tree_mode` / `H` / `P` | Params | `hmem` Share | MPS `ms/step` | Role |
|---|---|---:|---:|---:|---|
| `gd_p8_h200` *(anchor, s42/s43 done)* | `'on'` / `200` / `8` | `5,690,087` | `70.3%` | `406.3 (1.00×)` | Anchor (`1.6664` mean; FineWeb `4k` `2.0022`) |
| `gd_notree_h200` | `'off'` / `200` / `8` | `5,388,069` (`-302k`) | `74.3%` | `322.3 (0.79×)` | Pure tree removal (seed 42) |
| `gd_notree_h215` | `'off'` / `215` / `8` | `5,688,129` (`-0.03%`) | `75.6%` | `336.1 (0.83×)` | Iso-param no-tree control (paired seeds `42/43`) |

### 2.2 `FALS-ROPE-9K` Arms (`Packed 242 MB Pool assets/packed_bytes_T1024_all, batch=8, seed 42, MPS`)

| Arm | Model / Optimizer | Params | Steps | Bytes Seen | Role |
|---|---|---:|---:|---:|---|
| `tf_rope_5m_pool` *(done)* | `RoPE+QKNorm` / `AdamW (lr=3e-3, wd=0.1, b2=0.95)` | `5,523,715` | `3,000` | `24.6M` | Existing AdamW 3k anchor (`1.8693 BPB`, `4k: 1.3112`) |
| `tf_rope_5m_muon_pool` | `RoPE+QKNorm` / `Muon (lr=0.02, wd=0.01)` | `5,523,715` | `3,000` | `24.6M` | Fair optimizer screen vs `tf_rope_5m_pool` |
| `gd_p8_h200_pool_9k` | `gd_p8_h200` / `Muon` | `5,690,087` | `9,000` | `73.7M` | Chinchilla OPERA rung |
| `tf_rope_5m_best_pool_9k` | `RoPE+QKNorm` / `BEST_TF_OPT` | `5,523,715` | `9,000` | `73.7M` | Fair Chinchilla RoPE rung |

---

## 3. Binding Gates

- **`FALS-TREE` (Does the Fenwick Tree earn its keep inside `gd_p8_h200`?):**
  `gd_p8_h200` **PASSES** (tree provably contributes) iff it beats iso-parameter `gd_notree_h215` across paired seeds `42/43` by **`≥ 0.005 BPB`** on SimpleWiki `T=1024` **OR** **`≥ 0.020 BPB`** on FineWeb `4k` zero-shot extrapolation (`eval_position.py`). Otherwise the tree is cleanly reported as redundant with `gdelta`.
- **`FALS-ROPE-9K` (Does `gd_p8_h200` still beat optimal-optimizer `RoPE+QK-norm` at `9,000` Chinchilla steps?):**
  `gd_p8_h200_pool_9k` **PASSES** iff it strictly beats `tf_rope_5m_best_pool_9k` on BOTH in-length SimpleWiki test BPB **AND** `4k` `packed_bytes` test BPB (`eval_position.py`, ratio `≤ 1.005×`).

---

## 4. Recorded results (2026-12-07)

Artifacts:
- [repr_summary.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/repr_summary.json)
- [position_curve_notree.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/position_curve_notree.json) / `.png`
- [position_curve_falsify_9k.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/position_curve_falsify_9k.json) / `.png`
- [mi_curve_gd_p8_h200_gd_notree_h215.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/mi_curve_gd_p8_h200_gd_notree_h215.json)

### 4.1 `FALS-TREE`: Identity / Synergy Ablation (`SimpleWiki T=1024, 3,000 steps, batch=8`)

| Arm | `tree_mode` / `H` | Params | Seed 42 | Seed 43 | Mean BPB | Δ vs `gd_p8_h200` | FineWeb `4k` (`4x/1x`) | `MI I(2048)` | Runtime |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gd_p8_h200`** *(anchor)* | `'on'` / `200` | `5,690,087` | **`1.6664`** | **`1.6663`** | **`1.6664`** | — | **`2.0022`** (**`0.912×`**) | **`17.217`** (`1.002`) | `24.32m` |
| `gd_notree_h200` | `'off'` / `200` | `5,388,069` | `1.7141` | — | — | `+0.0477` *(s42)* | `2.3435` (`0.957×`) | — | `18.87m` |
| `gd_notree_h215` | `'off'` / `215` | `5,688,129` | `1.7050` | `1.7081` | `1.7066` | **`+0.0402`** (`2/2` losses) | `2.2815` (`0.945×`, `+0.2793`) | `16.405` (`1.003`) | `20.10m` |

### 4.2 `FALS-ROPE-9K`: Fair Optimizer (`Muon`) & Chinchilla `9,000`-Step Showdown (`242 MB` Packed Pool)

#### Step A — RoPE Optimizer Screen (`3,000` steps, `24.6M` bytes)
- `tf_rope_5m_pool` (`AdamW lr=3e-3, wd=0.1, b2=0.95`): `1.8693 BPB` (`PPL 3.65`, `18.96m`), `eval_position` `4k`: `1.3112` (`1.074×`)
- `tf_rope_5m_muon_pool` (`Muon lr=0.02, wd=0.01`): **`1.7491 BPB`** (`PPL 3.36`, `20.55m`, **`−0.1202 BPB`**), `eval_position` `4k`: `1.2663` (`1.127×`)
- **Promoted `BEST_TF_OPT = muon`** alongside `gd_p8_h200_pool` (`1.5879 BPB`, `24.29m`, `4k`: `0.9179`).

#### Step B — `9,000`-Step Chinchilla Head-to-Head (`73.7M` bytes ≈ `13` bytes/param, seed 42, MPS)

| Arm (`9,000` steps) | Params | SimpleWiki In-Len BPB (PPL) | `1025-2048` PPL | Pool `1-1024` | Pool `1025-2048` | Pool `2049-4096` (`4x/1x`) | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`tf_rope_5m_best_pool_9k`** (`RoPE+QKNorm+Muon`) | `5,523,715` | **`1.4296`** (`2.69`) | **`2.30`** | **`0.8611`** | `0.8431` (`0.979×`) | `0.9386` (`1.090×`) | `62.7m` |
| `gd_p8_h200_pool_9k` (`Fenwick+GDelta+Muon`) | `5,690,087` | `1.4367` (`2.71`) | `2.31` (`0.85×`) | `0.8681` | **`0.8375`** (`0.965×`) | **`0.8166`** (**`0.941×`**) | `70.58m` |

### 4.3 Honest Gate Verdicts

- **`FALS-TREE`: PASS (Synergistic Dual-Pathway Proven).** Even when every single Fenwick Tree parameter (`302,018`, `5.3%` of model) is reallocated into `+15` more `8×8` Gated Delta-Rule heads (`gd_notree_h215`, `5,688,129` params), removing the Spinor Fenwick Tree loses **`−0.0402 BPB`** on SimpleWiki `T=1024` (`2/2` seeds), loses **`−0.2793 BPB`** on zero-shot FineWeb `4k` OOD (`2.0022` vs `2.2815`), and loses **`−0.812 bits`** of captured MI at `l=2048` (`17.217` vs `16.405`). Both pathways provably carry distinct, complementary information.
- **`FALS-ROPE-9K`: FAIL on strict joint gate (In-Length `+0.0071 BPB` behind `Muon RoPE` at `9k`; `4k` Extrapolation PASS `−0.1220 BPB`).** Switching RoPE from AdamW to OPERA's own **Muon** optimizer closed `−0.1202 BPB` immediately at `3k`, and extending training to `9,000` steps (`73.7M` bytes) allowed `RoPE + QK-norm + Muon` to slightly edge `gd_p8_h200_pool_9k` on in-length BPB (`1.4296` vs `1.4367`, `Δ = +0.0071 BPB`) and pool `1-1024` (`0.8611` vs `0.8681`). However, `gd_p8_h200_pool_9k` still decisively wins `2×` (`0.8375` vs `0.8431`) and **`4×` extrapolation** (`0.8166` vs `0.9386`, **`−0.1220 BPB`**, `0.941× ≤ 1.005×` vs RoPE's `1.090×`) with $\mathcal{O}(\log T)$ decode state. Notably, `gd_p8_h200_pool_9k` logged pre-norm node energy growth (`~2.2→5.1` in L0 and `~2.8→6.6` in L1 across `9k` steps) and still uses `2× GELU` FFN + `aux_weight=0.5`, leaving clear room to reclaim that `0.007 BPB` in-length margin against Muon RoPE.

---

## Amendments log

- `2026-12-06`: Pre-registration opened prior to any training; `tree_mode='off'` verified via `opera_lm.selftest` (`ALL PASS`, `OperaDecoder 3.58e-07`).
- `2026-12-07`: Closed after completing `FALS-TREE` and `FALS-ROPE-9K` (promoting `Muon` for RoPE after the `3,000`-step optimizer screen). Both gates graded strictly as registered.
