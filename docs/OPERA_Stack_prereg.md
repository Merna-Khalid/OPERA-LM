# OPERA Orthogonal Stack (`node_product='none'` + Non-Cannibalizing CMS + `stream_conv=4`) — pre-registration (2026-12-05)

**Status: CLOSED (2026-12-05 — S-H1, S-H2, S-H3 ALL PASS across all 3 seeds).**
No stacked arm has been trained prior to registration. Edits to gates after
results are visible are protocol violations and void the arm.

---

## 1. Measured premises (`runs_reprs/repr_summary.json`, `docs/OPERA_StateKey_prereg.md` §7)

Three independent, orthogonal mechanisms improved the `dp2_d512_ann`
SimpleWiki byte baseline (`1.8357 BPB` 3-seed mean):

1. **`node_product='none'`** (`dp2_d512_ann_noprod`): `1.8183 / 1.8147 / 1.8130`
   (3-seed mean **`1.8153 ± 0.0027` BPB**, `−0.0204` vs `quat` `1.8357`,
   `~1.6×` faster tree compose).
2. **Non-cannibalizing dyadic Fenwick CMS (`hmem_nb=160, hmem_cms=((0, 128), (3, 16), (6, 16))`)**
   (`sk_cms_128_16_16`): `1.8122 / 1.8109 / 1.8121` (3-seed mean **`1.8118` BPB**,
   `−0.0239` vs `mc_off` `1.8357`), beating parameter-matched `sk_hebb160`
   (`1.8194`) on **3/3 paired seeds** (`−0.0076` test BPB, `−0.0152` on
   `1025–2048` SimpleWiki, `CE(2048) = 1.383 vs 1.409`), passing all 3
   `C2-H2` clauses (slow-bank ablation `+0.047–0.052`, `3.1×–8.6×`
   long-range asymmetry, `ℓ ≥ 3` compose grad² share `+76%`), at `−18.6%`
   less memory scan work.
3. **`stream_conv=4`** (`dp2_d512_ann_sc4`): `1.8262 / 1.8218` (2-seed mean
   **`1.8240` BPB**, `+4,096` params).

None of these three have ever been stacked together.

---

## 2. Registered arms (`dp2_d512_ann` SimpleWiki byte protocol, 3 paired seeds `42, 43, 44`)

Protocol: bytes, `T=1024`, `d=512`, `nb=128`, `L=2`, `3,000` steps, `batch=8`,
`head_mode='stream'`, `resid_mode='add'`, `resid_init_scale='auto'`,
`aux_anneal_frac=0.5`, `fold_impl='downsweep'`, `use_metal=True`,
`hmem_decay='gated'`, Muon `lr=0.02` / `muon_include='fusion_gate'` / `muon_wd=0.01`.

| Arm | `node_product` | `hmem_nb` | `hmem_cms` | `stream_conv` | Params | Role |
|---|---|---|---|---|---|---|
| `stk_np_hebb160` | `'none'` | `160` | `None` | `0` | `5,299,785` | Parameter-matched `noprod` + `160`-slot flat control |
| `stk_np_cms` | `'none'` | `160` | `((0, 128), (3, 16), (6, 16))` | `0` | `5,301,837` | `node_product='none'` + non-cannibalizing CMS |
| `stk_np_cms_sc4` | `'none'` | `160` | `((0, 128), (3, 16), (6, 16))` | `4` | `5,305,933` | Full 3-way orthogonal stack (`+ stream_conv=4`) |

---

## 3. Gates (registered)

- **`S-H1` (`stk_np_cms` adopt):**
  1. 3-seed mean BPB **`≤ 1.8003`** (`dp2_d512_ann_noprod` `1.8153 − 0.0150`);
  2. Strictly beats `stk_np_hebb160` on **all 3 paired seeds** (`42, 43, 44`);
  3. Beats `stk_np_hebb160` on SimpleWiki `1025–2048` BPB and `mi_curve.py`
     `CE(2048)`, with FineWeb `2049–4096` ratio `≤ 1.005×`.
- **`S-H2` (`stk_np_cms_sc4` additive step):**
  Beats `stk_np_cms` on **all 3 paired seeds** (`42, 43, 44`) by **≥ `0.005` BPB**
  mean improvement, with `≤ 0.5%` extrapolation regression on `eval_position.py`.
- **`S-H3` (Mechanism guard — binding):**
  On both `stk_np_cms` and `stk_np_cms_sc4`, zeroing slow banks (`m ∈ {1, 2}`)
  at eval degrades SimpleWiki BPB by **≥ `+0.020`**, hurts `1025–2048`
  strictly more than `0–64`, and increases `ℓ ≥ 3` compose-weight grad²
  share relative to `stk_np_hebb160`.
- **Stage 2 (conditional):** Unlocked if `S-H1` + `S-H3` pass (scale/depth
  check at `L=4` `dp4_d364_ann` / `d720`).

---

## 4. Recorded results (2026-12-05)

Artifacts: `runs_reprs/stage1_stack_eval.json`,
`runs_reprs/position_curve_stack.json`,
`runs_reprs/mi_curve_mc_off_stk_np_hebb160_stk_np_cms_stk_np_cms_sc4.json`.

### 4.1 Test BPB (3 paired seeds `42 / 43 / 44`, SimpleWiki bytes, `T=1024, 3000 steps`)

| Arm | Params | Seed 42 | Seed 43 | Seed 44 | Mean BPB | Δ vs `mc_off` | Δ vs paired prev |
|---|---|---|---|---|---|---|---|
| `mc_off` (`quat`, `nb=128`) | `4,873,225` | `1.8436` | `1.8296` | `1.8340` | **`1.8357`** | — | — |
| `dp2_d512_ann_noprod` (`none`, `nb=128`) | `4,873,225` | `1.8183` | `1.8147` | `1.8130` | **`1.8153`** | `−0.0204` | `−0.0204` |
| `stk_np_hebb160` (`none`, flat `nb=160`) | `5,299,785` | `1.8085` | `1.8054` | `1.8049` | **`1.8063`** | `−0.0294` | `−0.0090` |
| `stk_np_cms` (`none`, CMS `(128,16,16)`) | `5,301,837` | `1.7998` | `1.7970` | `1.7978` | **`1.7982`** | `−0.0375` | **`−0.0081`** (3/3 wins vs `hebb160`) |
| `stk_np_cms_sc4` (+ `stream_conv=4`) | `5,305,933` | `1.7918` | `1.7937` | `1.7877` | **`1.7910`** | **`−0.0447`** | **`−0.0072`** (3/3 wins vs `cms`) |

- **`S-H1` BPB:** `1.7982 ≤ 1.8003` and `stk_np_cms` beats `stk_np_hebb160` on **3/3 paired seeds** (`−0.0087 / −0.0084 / −0.0071`). **PASS.**
- **`S-H2` BPB:** `stk_np_cms_sc4` beats `stk_np_cms` on **3/3 paired seeds** (`−0.0081 / −0.0033 / −0.0101`, mean **`−0.0072 ≥ 0.005`**). **PASS.**

### 4.2 Long-context bands, `mi_curve.py` (seed 42), and FineWeb 4k extrapolation (seed 42)

| Arm | SW `overall` (3s) | SW `512-1024` (3s) | SW `1025-2048` (3s) | `I(2048)` (`2x/1x`) | `CE(2048)` | FW `1-1024` | FW `2049-4096` (`4x/1x`) |
|---|---|---|---|---|---|---|---|
| `mc_off` | — | — | — | `14.311` (`0.948×`) | `1.435` | `2.6153` | `2.5884` (`0.990×`) |
| `stk_np_hebb160` | `1.6561` | `1.6463` | `1.6625` | `15.030` (`0.962×`) | `1.400` | `2.6452` | `2.5978` (`0.982×`) |
| `stk_np_cms` | `1.6403` | `1.6353` | **`1.6431`** (`−0.0194`) | **`15.672`** (`0.993×`) | **`1.376`** (`−0.024`) | `2.6730` | `2.6349` (`0.986×`) |
| `stk_np_cms_sc4` | **`1.6347`** | **`1.6248`** | **`1.6398`** | `15.237` (`0.972×`) | **`1.373`** | `2.6474` | `2.6175` (`0.989×`) |

- **`S-H1` long-context & extrapolation:** `stk_np_cms` beats `stk_np_hebb160` on SW `1025–2048` (`1.6431 < 1.6625`, 3/3 seeds) and `CE(2048)` (`1.376 < 1.400`), with FineWeb `2049–4096` ratio `0.986× ≤ 1.005×`. **PASS.**
- **`S-H2` extrapolation:** `stk_np_cms_sc4` FineWeb `4x/1x` ratio is `0.989×` (`+0.30%` relative to `stk_np_cms`'s `0.986×`, within `≤ 0.5%`). **PASS.**

### 4.3 Mechanism guard (`S-H3` — 3/3 seeds)

- **Zeroing slow banks (`m ∈ {1, 2}`) ΔBPB (`overall / 0-64 / 1025-2048`):**
  - `stk_np_cms`: seed 42 `+0.0573 / +0.0161 / +0.0617` (`3.8×`), seed 43 `+0.0546 / +0.0164 / +0.0593` (`3.6×`), seed 44 `+0.0507 / +0.0062 / +0.0543` (`8.7×`).
  - `stk_np_cms_sc4`: seed 42 `+0.0590 / +0.0220 / +0.0636` (`2.9×`), seed 43 `+0.0454 / +0.0100 / +0.0483` (`4.8×`), seed 44 `+0.0458 / +0.0029 / +0.0499` (`17.4×`).
  Every seed degrades overall BPB by `≥ +0.020` and degrades `1025-2048` strictly more than `0-64`.
- **`ℓ ≥ 3` compose-weight grad² share (`42 / 43 / 44` → mean):**
  - `stk_np_hebb160`: `0.0940 / 0.0673 / 0.0904` → **`0.0839`**
  - `stk_np_cms`: `0.1171 / 0.1261 / 0.1233` → **`0.1222`** (`+45.6%`)
  - `stk_np_cms_sc4`: `0.1180 / 0.1172 / 0.1231` → **`0.1194`** (`+42.3%`)
- **`S-H3` Verdict:** **PASS across all 3 seeds on both CMS arms.**

---

## Amendments log

2026-12-05: Stage 1 closed (`S-H1`, `S-H2`, `S-H3` ALL PASS). Stage 2 scaling & depth confirmation pre-registered in `docs/OPERA_Stack_Stage2_prereg.md` across both `L=4, d=512` and `L=2, d=720`.
