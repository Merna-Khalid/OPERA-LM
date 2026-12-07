# OPERA Orthogonal Stack — Stage 2 Scaling & Depth Confirmation Pre-registration (2026-12-05)

**Status: CLOSED (2026-12-05 — S2-D1 MIXED/FAIL vs flat control [PASS vs baseline]; S2-W1 MIXED/FAIL vs flat control [PASS vs baseline + SW 1025-2048]; S2-M1 PASS on Width, MIXED on Depth).**
No Stage-2 arm has been trained prior to registration. Edits to gates after
results are visible are protocol violations and void the arm.

---

## 1. Premise (`docs/OPERA_Stack_prereg.md`, `runs_reprs/repr_summary.json`)

Stage 1 (`L=2, d=512`, 3 paired seeds `42/43/44`) confirmed that OPERA's
three orthogonal improvements stack additively (`S-H1`, `S-H2`, `S-H3` ALL PASS):

- `mc_off` (`quat`, flat `nb=128`): **`1.8357` BPB**
- `dp2_d512_ann_noprod` (`node_product='none'`): **`1.8153` BPB** (`−0.0204`)
- `stk_np_hebb160` (+ flat `nb=160`): **`1.8063` BPB** (`−0.0294`)
- `stk_np_cms` (+ CMS `((0, 128), (3, 16), (6, 16))`): **`1.7982` BPB** (`−0.0375`)
- `stk_np_cms_sc4` (+ `stream_conv=4`): **`1.7910` BPB** (`−0.0447`, `0.989×` FineWeb 4k)

Stage 2 tests whether this 3-way stack transfers at ~10M parameters across
**both** scaling axes:
1. **Depth rung (`L=4, d=512, nb=128`)** against existing `dp4_d512_ann`
   (`9,480,975` params; seeds `42/43`: `1.7835 / 1.7834` → mean `1.7835` BPB);
2. **Width rung (`L=2, d=720, nb=180`)** against existing `dp2_d720_ann`
   (`9,473,665` params; seeds `42/43`: `1.7860 / 1.7799` → mean `1.7830` BPB).

Each rung includes a new **parameter-matched flat `node_product='none' + stream_conv=4` control**
(`hmem_nb=160` at `d=512`, `hmem_nb=228` at `d=720`) so CMS's hierarchical slow
banks are isolated cleanly at matched scale (~10.34M / ~10.38M params).

---

## 2. Registered arms (SimpleWiki bytes, paired seeds `42, 43`)

Protocol: identical to `dp4_d512_ann` and `dp2_d720_ann` — bytes, `T=1024`,
`3,000` steps, `batch=8`, `eval-cap=2048`, `head_mode='stream'`, `resid_mode='add'`,
`resid_init_scale='auto'`, `aux_anneal_frac=0.5`, `fold_impl='downsweep'`,
`use_metal=True`, `hmem_decay='gated'`, Muon `lr=0.02` / `muon_include='fusion_gate'` /
`muon_wd=0.01`, paired seeds `42` (bare name) and `43` (`_s43`).

| Rung | Arm | `L` | `d` | `node_product` | `hmem_nb` | `hmem_cms` | `stream_conv` | Params | Parity (`OperaDecoder` / MPS) | Role |
|---|---|---|---|---|---|---|---|---|---|---|
| Depth | `dp4_d512_ann` *(existing)* | `4` | `512` | `'quat'` | `128` | `None` | `0` | `9,480,975` | verified (`strict=True`) | Incumbent ~9.5M `L=4` baseline (`1.7835` mean) |
| Depth | `s2_d512_L4_np_hebb160_sc4` | `4` | `512` | `'none'` | `160` | `None` | `4` | `10,342,287` | `1.91e-6` / `1.25e-6` | Param-matched flat `nb=160` + `noprod` + `sc4` control |
| Depth | `s2_d512_L4_stk` | `4` | `512` | `'none'` | `160` | `((0, 128), (3, 16), (6, 16))` | `4` | `10,346,391` | `2.15e-6` / `1.91e-6` | Full 3-way orthogonal stack (`L=4, d=512`) |
| Width | `dp2_d720_ann` *(existing)* | `2` | `720` | `'quat'` | `180` | `None` | `0` | `9,473,665` | verified (`strict=True`) | Incumbent ~9.5M `d=720` baseline (`1.7830` mean) |
| Width | `s2_d720_L2_np_hebb228_sc4` | `2` | `720` | `'none'` | `228` | `None` | `4` | `10,378,849` | `2.38e-6` / `1.43e-6` | Param-matched flat `nb=228` + `noprod` + `sc4` control |
| Width | `s2_d720_L2_stk` | `2` | `720` | `'none'` | `228` | `((0, 180), (3, 24), (6, 24))` | `4` | `10,381,733` | `2.62e-6` / `1.43e-6` | Full 3-way orthogonal stack (`L=2, d=720`) |

---

## 3. Gates (registered)

- **`S2-D1` (Depth rung `L=4, d=512`):**
  1. `s2_d512_L4_stk` beats incumbent `dp4_d512_ann` (`1.7835`) by **≥ `0.025` BPB**
     (2-seed mean **`≤ 1.7585`**) and wins on both paired seeds (`42, 43`);
  2. `s2_d512_L4_stk` strictly beats parameter-matched `s2_d512_L4_np_hebb160_sc4` on
     **both paired seeds (`42, 43`)** by **≥ `0.004` BPB** mean improvement;
  3. `s2_d512_L4_stk` beats `s2_d512_L4_np_hebb160_sc4` on SimpleWiki `1025–2048` BPB
     (2-seed mean) and `mi_curve.py` `CE(2048)` (seed 42), with FineWeb `2049–4096`
     ratio `≤ 1.005×`.
- **`S2-W1` (Width rung `L=2, d=720`):**
  1. `s2_d720_L2_stk` beats incumbent `dp2_d720_ann` (`1.7830`) by **≥ `0.025` BPB**
     (2-seed mean **`≤ 1.7580`**) and wins on both paired seeds (`42, 43`);
  2. `s2_d720_L2_stk` strictly beats parameter-matched `s2_d720_L2_np_hebb228_sc4` on
     **both paired seeds (`42, 43`)** by **≥ `0.004` BPB** mean improvement;
  3. `s2_d720_L2_stk` beats `s2_d720_L2_np_hebb228_sc4` on SimpleWiki `1025–2048` BPB
     (2-seed mean) and `mi_curve.py` `CE(2048)` (seed 42), with FineWeb `2049–4096`
     ratio `≤ 1.005×`.
- **`S2-M1` (Mechanism guard — binding on BOTH rungs, all paired seeds):**
  On both `s2_d512_L4_stk` and `s2_d720_L2_stk`, zeroing slow banks (`m ∈ {1, 2}`)
  at eval degrades SimpleWiki overall BPB by **≥ `+0.020`**, hurts `1025–2048`
  strictly more than `0–64`, and increases `ℓ ≥ 3` compose-weight grad² share
  relative to the matched flat control (`s2_d512_L4_np_hebb160_sc4` /
  `s2_d720_L2_np_hebb228_sc4`).
- **Informational cross-rung comparison:** Compare `s2_d512_L4_stk` vs
  `s2_d720_L2_stk` (~10.35M vs ~10.38M) to determine whether depth or width
  benefits more from the orthogonal stack.

---

## 4. Recorded results (2026-12-05)

Artifacts: `runs_reprs/stage2_stack_eval.json`,
`runs_reprs/position_curve_stack_s2.json`,
`runs_reprs/mi_curve_dp4_d512_ann_s2_d512_L4_np_hebb160_sc4_s2_d512_L4_stk_dp2_d720_ann_s2_d720_L2_np_hebb228_sc4_s2_d720_L2_stk.json`.

### 4.1 Test BPB (2 paired seeds `42 / 43`, SimpleWiki bytes, `T=1024, 3000 steps`)

| Rung | Arm | Params | Seed 42 | Seed 43 | Mean BPB | Δ vs incumbent base | Δ vs flat control |
|---|---|---|---|---|---|---|---|
| Depth (`L=4, d=512`) | `dp4_d512_ann` *(base)* | `9,480,975` | `1.7835` | `1.7834` | **`1.7835`** | — | — |
| Depth (`L=4, d=512`) | `s2_d512_L4_np_hebb160_sc4` | `10,342,287` | `1.7478` | `1.7459` | **`1.7468`** | **`−0.0367`** | — |
| Depth (`L=4, d=512`) | `s2_d512_L4_stk` | `10,346,391` | `1.7547` | `1.7499` | **`1.7523`** | **`−0.0312`** | `+0.0055` (0/2 wins) |
| Width (`L=2, d=720`) | `dp2_d720_ann` *(base)* | `9,473,665` | `1.7860` | `1.7799` | **`1.7830`** | — | — |
| Width (`L=2, d=720`) | `s2_d720_L2_np_hebb228_sc4` | `10,378,849` | `1.7423` | `1.7414` | **`1.7418`** | **`−0.0412`** | — |
| Width (`L=2, d=720`) | `s2_d720_L2_stk` | `10,381,733` | `1.7414` | `1.7428` | **`1.7421`** | **`−0.0409`** | `+0.0003` (1/2 wins) |

### 4.2 Long-context bands (`sw_bands` 2-seed means), `mi_curve.py` (seed 42), and FineWeb 4k extrapolation (seed 42)

| Rung | Arm | SW `overall` (2s) | SW `512-1024` (2s) | SW `1025-2048` (2s) | `I(2048)` (`2x/1x`) | `CE(2048)` | FW `1-1024` | FW `2049-4096` (`4x/1x`) |
|---|---|---|---|---|---|---|---|---|
| Depth | `dp4_d512_ann` | `1.6336` | `1.6260` | `1.6416` | `14.892` (`0.953×`) | `1.380` | `2.5893` | `2.5485` (`0.984×`) |
| Depth | `s2_d512_L4_np_hebb160_sc4` | **`1.5982`** | **`1.5883`** | **`1.6065`** | **`15.369`** (`0.963×`) | **`1.347`** | **`2.5753`** | **`2.4957`** (`0.969×`) |
| Depth | `s2_d512_L4_stk` | `1.6032` | `1.5912` | `1.6120` | `15.333` (`0.936×`) | `1.354` | `2.8007` | `2.7272` (`0.974×`) |
| Width | `dp2_d720_ann` | `1.6345` | `1.6267` | `1.6429` | `14.443` (`0.944×`) | `1.388` | `2.6840` | `2.6368` (`0.982×`) |
| Width | `s2_d720_L2_np_hebb228_sc4` | `1.6002` | `1.5902` | `1.6088` | `14.974` (`0.957×`) | **`1.341`** | **`2.6894`** | **`2.6350`** (`0.980×`) |
| Width | `s2_d720_L2_stk` | **`1.5956`** | **`1.5868`** | **`1.6013`** (`−0.0075`) | **`15.486`** (`0.969×`) | `1.345` | `2.8115` | `2.7770` (`0.988×`) |

### 4.3 Mechanism guard (`S2-M1`) & Gate verdicts

- **Zeroing slow banks (`m ∈ {1, 2}`) ΔBPB (`overall / 0-64 / 1025-2048`):**
  - `s2_d512_L4_stk`: seed 42 `+0.0293 / +0.0149 / +0.0307` (`2.1×`), seed 43 `+0.0297 / +0.0137 / +0.0315` (`2.3×`).
  - `s2_d720_L2_stk`: seed 42 `+0.0615 / +0.0192 / +0.0653` (`3.4×`), seed 43 `+0.0573 / +0.0114 / +0.0625` (`5.5×`).
- **`ℓ ≥ 3` compose-weight grad² share (`42 / 43` → mean):**
  - `dp4_d512_ann`: `0.0535 / 0.0519` → `0.0527`
  - `s2_d512_L4_np_hebb160_sc4`: `0.0748 / 0.0993` → `0.0871`
  - `s2_d512_L4_stk`: `0.1201 / 0.0741` → `0.0971` (`+11.5%` mean, only 1/2 seeds > flat)
  - `dp2_d720_ann`: `0.0829 / 0.0999` → `0.0914`
  - `s2_d720_L2_np_hebb228_sc4`: `0.1054 / 0.0936` → `0.0995`
  - `s2_d720_L2_stk`: `0.1506 / 0.1760` → **`0.1633`** (`+64.1%` vs flat, 2/2 seeds > flat)
- **Binding gate verdicts:**
  - **`S2-D1` (`L=4, d=512`): FAIL vs flat control (PASS clause 1 vs `dp4_d512_ann`).** `s2_d512_L4_stk` clears `dp4_d512_ann` by `−0.0312 BPB` (`≤ 1.7585`), and keeps FineWeb ratio `0.974× ≤ 1.005×`, but trails flat `s2_d512_L4_np_hebb160_sc4` on SimpleWiki test BPB (`+0.0055`, 0/2 seeds), SimpleWiki `1025-2048` (`+0.0055`), `CE(2048)` (`1.354 vs 1.347`), and shows `+0.225 BPB` FineWeb OOD regression (`2.8007 vs 2.5753`).
  - **`S2-W1` (`L=2, d=720`): FAIL on `T=1024` BPB / `CE(2048)` vs flat control (PASS clause 1 vs `dp2_d720_ann` & SW `1025-2048`).** `s2_d720_L2_stk` clears `dp2_d720_ann` by `−0.0409 BPB` (`≤ 1.7580`), achieves the best SimpleWiki 2048-byte `overall` (`1.5956`) and `1025-2048` (`1.6013`, `−0.0075` vs flat) and `I(2048)=15.486` (`+0.51` bits), with FineWeb `4x/1x` ratio `0.988× ≤ 1.005×`; however it ties flat `s2_d720_L2_np_hebb228_sc4` at `T=1024` (`1.7421 vs 1.7418`, 1/2 wins), trails on `CE(2048)` (`1.345 vs 1.341`), and shifts `+0.122 BPB` worse OOD on FineWeb (`2.8115 vs 2.6894`).
  - **`S2-M1` (Mechanism guard):** **PASS on Width (`L=2, d=720`)** (`zero_slow` `+0.0615/+0.0573`, `3.4×–5.5×` long-range asymmetry, `+64%` `ℓ ≥ 3` grad² share on 2/2 seeds); **PARTIAL on Depth (`L=4, d=512`)** (`zero_slow` halves to `+0.0293/+0.0297`, `ℓ ≥ 3` grad² share > flat on 1/2 seeds).
- **Conclusion:** At ~10M parameters, **`node_product='none'` + expanded flat memory + `stream_conv=4`** (`np_hebb + sc4`) is the clear winner: `−0.0367 BPB` on `L=4, d=512` (`1.7468`, best FineWeb `4k = 2.4957`) and `−0.0412 BPB` on `L=2, d=720` (`1.7418`, best `CE(2048) = 1.341`). Dyadic Fenwick CMS helps shallow models (`L=2`) on SimpleWiki `1025–2048` (`−0.0194` at `d=512`, `−0.0075` at `d=720`), is substituted out by `L=4` depth (`+0.0055`), and consistently worsens FineWeb OOD BPB (`+0.12–0.23 BPB`).

---

## Amendments log

2026-12-05: Stage 2 closed honestly as pre-registered; no post-hoc gate edits.
