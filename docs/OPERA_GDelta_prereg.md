# OPERA Small-Block Selective-Erase Gated Delta-Rule Study — Pre-registration (2026-12-06)

**Status: CLOSED (2026-12-06 — `GD-H1`, `GD-H2`, `GD-H3`, `GD-H4` ALL PASS DECISIVELY).**
No `gd_*` arm has been trained prior to registration. Edits to gates after
results are visible are protocol violations and void the arm.

---

## 1. Premise (`docs/OPERA_MemAlloc_prereg.md`, `opera_lm/hmem_kernel.py`, `opera_lm/model.py`)

Our iso-parameter memory-allocation study (`ma_d384_h400`: `5,690,857` params,
`hmem_nb=400`, `~70.3%` memory share) achieved **`1.7660 BPB`** on SimpleWiki
(`T=1024`), **`1.7098 BPB`** on the full `242 MB` packed byte pool (vs tuned
RoPE's `1.8693 BPB`), **`2.5470 BPB`** (`0.975×`) on FineWeb `4k` OOD (vs RoPE's
`2.8829`), and **`0.933` (`93.3%`)** on `MQAR N=64` (`T=512`, up from `0.777` at
`hmem_nb=208`).

Yet three quantitative signatures from Phase 1 (`#2` diagnostic + `mi_curve.py`)
point to the exact same algebraic bottleneck in `hmem_rule='hebbian'`:
1. **`MQAR N=64` drop (`0.999 → 0.933`, `[256+): 0.92`):** 1D Hebbian
   quaternion slots have no orthogonal subspace — a slot can only decay
   uniformly (`α_t M_{t-1}`), never selectively erase or overwrite a stale key.
2. **Captured-MI plateau past `l ≈ 192` (`I(192)=16.057 → I(1024)=15.736 → I(2048)=15.431`):**
   superposition cross-talk caps net retrievable bits beyond ~200 bytes.
3. **Parameter efficiency:** scaling capacity only by adding slots `H` leaves
   state linear (`4H` floats), whereas organizing memory into `H` small
   `P × P` matrix heads (`S_t ∈ R^{H×P×P}`) governed by the selective-erase
   Gated Delta Rule (`hmem_rule='gdelta'`):
   $$S_t = \alpha_t S_{t-1}(I - \beta_t k_{t-1} k_{t-1}^T) + \beta_t v_t k_{t-1}^T, \qquad r_t = S_t k_t$$
   gives **`P`-times larger associative state (`H P²` vs `4H`)** at identical
   projection matrix cost (`D = H·P` vs `4H`), exact `O(1)` per-token decode
   (`OperaDecoder`), zero token-token attention, and optional Householder
   reflection overwrites (`β_max = 2.0`, cf. DeltaNet / Gated DeltaNet).

---

## 2. Protocol & Registered Arms (`SimpleWiki bytes, T=1024, 3,000 steps, batch=8, eval-cap=2048`)

All arms share the exact `ma_d384_h400` macro-stack and `_DP` recipe:
`d=384, nb=96, L=2, head_mode='stream', resid_mode='add', resid_init_scale='auto',`
`aux_anneal_frac=0.5, fold_impl='downsweep', use_metal=True, hmem_decay='gated',`
`node_product='none', stream_conv=4, trim_fusion_gate=True`, Muon `lr=0.02` /
`muon_include='fusion_gate'` / `muon_wd=0.01`, AdamW `max_lr=1e-3`, `warmup=500`.

| Arm | `hmem_rule` / `P` / `H` | `beta_max` | Params | State / Layer | MPS `ms/step` | Parity (`OperaDecoder` / Metal) | Role |
|---|---|---:|---:|---:|---:|---|---|
| `ma_d384_h400` *(anchor)* | `hebbian` / `4` (quat) / `400` | — | `5,690,857` | `1,600` | `237.3 (1.00×)` | verified | Phase-1 winner (`1.7660` 2-seed mean; FineWeb `4k` `2.5470`; `MQAR N=64: 0.933`; Pool `1.7098`) |
| `gd_p4_h372` | `gdelta` / `4` / `372` | `1.0` | `5,696,471` (`+0.10%`) | `5,952` (`3.72×`) | `308.9 (1.30×)` | `4.77e-7` / `<1e-5` | Projection-write Delta-Rule (`4×4` blocks, `β ∈ (0, 1)`) |
| `gd_p4_h372_b2` | `gdelta` / `4` / `372` | `2.0` | `5,696,471` (`+0.10%`) | `5,952` (`3.72×`) | `309.0 (1.30×)` | `4.77e-7` / `<1e-5` | Householder-capable Delta-Rule (`4×4` blocks, `β ∈ (0, 2)`) |
| `gd_p8_h200` | `gdelta` / `8` / `200` | `1.0` | `5,690,087` (`-0.01%`) | `12,800` (`8.00×`) | `429.8 (1.81×)` | `4.77e-7` / `<1e-5` | Orthogonal-subspace `8×8` blocks (`β ∈ (0, 1)`) |
| `gd_p8_h200_b2` | `gdelta` / `8` / `200` | `2.0` | `5,690,087` (`-0.01%`) | `12,800` (`8.00×`) | `412.6 (1.74×)` | `4.77e-7` / `<1e-5` | Householder-capable `8×8` blocks (`β ∈ (0, 2)`) |

---

## 3. Execution Stages & Binding Gates

1. **Stage 1a (Seed 42 Screen):** Train all 4 `gd_*` arms serially on MPS (`3,000`
   steps, SimpleWiki bytes). Select `BEST_GD` (lowest SimpleWiki `T=1024` BPB;
   if a second arm is within `0.002` BPB, confirm it on seed 43 alongside `BEST_GD`).
2. **Stage 1b (Confirmation & Stress-Tests):**
   - Paired `--seed 43` confirmation on `<BEST_GD>_s43`.
   - `experiments/eval_position.py` (`4k` FineWeb zero-shot) on `ma_d384_h400`, all 4
     `gd_*` arms, and `tf_rope_5m_lr3e3`.
   - `experiments/mi_curve.py` (`lmax=2048, n_seqs=64`) on `ma_d384_h400` vs `<BEST_GD>`.
   - `experiments/mqar.py` (`T=512, N=8,16,32,64, steps=2000, batch=64, seed=42`) with
     `<BEST_GD>` config (`<BEST_GD>_T512`).
   - Full `242 MB` packed byte pool (`assets/packed_bytes_T1024_all`, `3,000` steps,
     seed 42) on `<BEST_GD>_pool` + `4k` `eval_position.py`.

### Binding Gates

- **`GD-H1` (SimpleWiki ID `T=1024`, paired seeds `42/43`):**
  Best `gd_*` arm strictly beats `ma_d384_h400` (`1.7660 BPB` 2-seed mean) by
  **≥ `0.010` BPB** across paired seeds `42, 43` at `≤ 5.70M` params.
- **`GD-H2` (`4×` FineWeb OOD & `l > 192` MI Curve):**
  Best `gd_*` arm preserves flat FineWeb `4k` ratio (`2049-4096 / 1-1024 ≤ 1.005×`),
  beats `ma_d384_h400` on FineWeb `2049-4096` (`< 2.5470 BPB`), and lifts
  captured MI at `l=1024` (`> 15.736 bits`) and `l=2048` (`> 15.431 bits`) with
  `growth x2 extrap > 0.981`.
- **`GD-H3` (Exact Recall `MQAR` `T=512`, `N=8..64`):**
  Best `gd_*` config beats `ma_d384_h400_T512` (`N=64: 0.933`) to **`N=64 ≥ 0.985`**.
- **`GD-H4` (Full `242 MB` Packed Pool Generalization):**
  Best `gd_*` config trained on `assets/packed_bytes_T1024_all` (`3,000` steps,
  seed 42) strictly beats `ma_d384_h400_pool` (`1.7098 BPB` in-length,
  `1.1203 BPB` at `4k`).

---

## 4. Recorded results (2026-12-06)

Artifacts:
- [repr_summary.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/repr_summary.json)
- [position_curve_gdelta.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/position_curve_gdelta.json) / `.png`
- [position_curve_gdelta_pool.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/position_curve_gdelta_pool.json) / `.png`
- [mi_curve_ma_d384_h400_gd_p8_h200.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/mi_curve_ma_d384_h400_gd_p8_h200.json)
- [mqar_ma_d384_h400_T512.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/mqar_ma_d384_h400_T512.json), [mqar_gd_p8_h200_T512.json](file:///Users/mernahafez/Documents/OPERA-spinor/opera-lm/runs_reprs/mqar_gd_p8_h200_T512.json)

### 4.1 SimpleWiki Bytes (`T=1024, 3,000 steps, batch=8, MPS`)

| Arm | `hmem_rule` / `P` / `H` / `β_max` | Params | Seed 42 | Seed 43 | Mean BPB | Δ vs `ma_d384_h400` | Mean Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `ma_d384_h400` *(anchor)* | `hebbian` / `4` / `400` / — | `5,690,857` | `1.7694` | `1.7626` | `1.7660` | — | `13.94m` |
| `gd_p4_h372` | `gdelta` / `4` / `372` / `1.0` | `5,696,471` | `1.7260` | — | — | `−0.0434` *(s42)* | `18.11m` |
| `gd_p4_h372_b2` | `gdelta` / `4` / `372` / `2.0` | `5,696,471` | `1.7750` | — | — | `+0.0056` *(s42)* | `18.24m` |
| **`gd_p8_h200`** | **`gdelta` / `8` / `200` / `1.0`** | `5,690,087` | **`1.6664`** | **`1.6663`** | **`1.6664`** | **`−0.0997`** (`2/2` wins) | `24.32m` |
| `gd_p8_h200_b2` | `gdelta` / `8` / `200` / `2.0` | `5,690,087` | `1.6716` | — | — | `−0.0978` *(s42)* | `24.36m` |
| `tf_rope_5m_lr3e3` *(RoPE)* | — | `5,523,715` | `1.9192` | `1.9317` | `1.9255` | `+0.1595` | `20.32m` |

### 4.2 FineWeb `4k` Zero-Shot Extrapolation (`eval_position.py`, 236 docs, seed 42, MPS)

| Arm | `1-1024` | `1025-2048` (`2x/1x`) | `2049-4096` (`4x/1x`) |
|---|---:|---:|---:|
| `tf_rope_5m_lr3e3` | `2.7982` | `2.8066` (`1.003×`) | `2.8829` (`1.030×`) |
| `ma_d384_h400` | `2.6112` | `2.5417` (`0.973×`) | `2.5470` (`0.975×`) |
| `gd_p4_h372` | `2.5613` | `2.4956` (`0.974×`) | `2.4857` (`0.970×`) |
| `gd_p4_h372_b2` | `2.5496` | `2.5064` (`0.983×`) | `2.4962` (`0.979×`) |
| **`gd_p8_h200`** | **`2.1962`** | **`2.0174`** (`0.919×`) | **`2.0022`** (**`0.912×`**) |
| `gd_p8_h200_b2` | `2.2466` | `2.1064` (`0.938×`) | `2.0882` (`0.929×`) |

### 4.3 Captured-MI Curve (`mi_curve.py`, 64 `test_long` docs, `m=32`, `lmax=2048`)

| Arm | `slope[16..1024]` | `I(128)` | `I(192)` | `I(1024)` | `I(2048)` | `growth x2 in-len` | `growth x2 extrap` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ma_d384_h400` | `0.107` | `15.766` | `16.057` | `15.736` | `15.431` | `0.999` | `0.981` |
| **`gd_p8_h200`** | `0.107` | **`17.050`** | **`17.305`** | **`17.177`** | **`17.217`** | `0.997` | **`1.002`** |

### 4.4 Exact Recall `MQAR` (`T=512`, `N = 8, 16, 32, 64`, `2,000` steps, `batch=64`, seed 42, MPS)

| Model | `N=8` | `N=16` | `N=32` | `N=64` | `N=64` `[0,32)` | `N=64` `[256+)` |
|---|---:|---:|---:|---:|---:|---:|
| `tf_rope_5m_T512` (`6.16M`) | `0.103` | `0.066` | `0.042` | `0.024` | `0.01` | `0.03` |
| `mb_ctrl_57m_T512` (`hmem_nb=208`) | `1.000` | `1.000` | `0.988` | `0.777` | `0.84` | `0.75` |
| `ma_d384_h400_T512` (`hmem_nb=400`) | `1.000` | `1.000` | `0.999` | `0.933` | `0.97` | `0.92` |
| **`gd_p8_h200_T512` (`P=8, H=200`)** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.00`** | **`1.00`** |

### 4.5 Full `242 MB` Packed Byte Pool (`assets/packed_bytes_T1024_all`, `3,000` steps, `batch=8`, seed 42, MPS)

| Arm | Params | SimpleWiki In-Len BPB (PPL) | `1025-2048` PPL | Pool `1-1024` (`eval_pos`) | Pool `1025-2048` | Pool `2049-4096` (`4x/1x`) | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| `tf_rope_5m_pool` | `5,523,715` | `1.8693` (`3.65`) | `3.09` | `1.2213` | `1.2472` (`1.021×`) | `1.3112` (`1.074×`) | `18.96m` |
| `ma_d384_h400_pool` | `5,690,857` | `1.7098` (`3.27`) | `2.84` (`0.87×`) | `1.1489` | `1.1403` (`0.993×`) | `1.1203` (`0.975×`) | `14.61m` |
| **`gd_p8_h200_pool`** | `5,690,087` | **`1.5879`** (**`3.01`**) | **`2.52`** (`0.84×`) | **`0.9710`** | **`0.9415`** (`0.970×`) | **`0.9179`** (**`0.945×`**) | `24.29m` |

### 4.6 Binding Gate Verdicts

- **`GD-H1`: PASS (`−0.0997 BPB`, ~`10×` threshold).** `gd_p8_h200` (`5,690,087` params) achieves **`1.6664` / `1.6663` → `1.6664 BPB`** vs `ma_d384_h400`'s `1.7660 BPB` across paired seeds `42/43` (and **`−0.2591 BPB`** vs tuned `tf_rope_5m_lr3e3` `1.9255`). At matched ~5.7M params and `3,000` steps, it even outperforms prior `~10.4M`-param Hebbian models (`1.7418–1.7468 BPB`) by `> 0.075 BPB`. Projection erase `β_max = 1.0` cleanly beat Householder `β_max = 2.0` at both `P=4` (`−0.0490`) and `P=8` (`−0.0052`).
- **`GD-H2`: PASS.** `gd_p8_h200` drops FineWeb `4k` OOD by **`−0.5448 BPB`** vs `ma_d384_h400` (`2.0022` vs `2.5470`, ratio `0.912× ≤ 1.005×`) and **`−0.8807 BPB`** vs `tf_rope_5m_lr3e3` (`2.8829`), while lifting captured MI at `l=1024` (`17.177` vs `15.736`, `+1.441 bits`) and `l=2048` (`17.217` vs `15.431`, `+1.786 bits`) with `growth x2 extrap = 1.002` (eliminating the `l > 192` plateau/droop).
- **`GD-H3`: PASS.** `gd_p8_h200_T512` solves `MQAR` (`T=512, N=64`) to **`1.000` (`100.0%`)** at every key-to-query distance bin `[0, 32)` through `[256+)`, eliminating the `0.933` (`0.92` at `256+`) interference ceiling of `ma_d384_h400`.
- **`GD-H4`: PASS.** Trained on the full `242 MB` packed byte pool, `gd_p8_h200_pool` improves in-length SimpleWiki BPB by **`−0.1219 BPB`** over `ma_d384_h400_pool` (`1.5879` vs `1.7098`, and **`−0.2814 BPB`** over `tf_rope_5m_pool`), and improves `4k` pool test BPB by **`−0.2024 BPB`** (`0.9179` vs `1.1203`, `0.945×`, and **`−0.3933 BPB`** vs `tf_rope_5m_pool`'s `1.3112`).

---

## Amendments log

- `2026-12-06`: Pre-registration opened prior to any `gd_*` training; parity verified via `opera_lm.selftest` (`ALL PASS`).
- `2026-12-06`: Study closed after paired seed-43 confirmation, FineWeb `4k` OOD, MI curve, `MQAR`, and `242 MB` packed pool evaluations; all four gates (`GD-H1`–`GD-H4`) PASSED.
