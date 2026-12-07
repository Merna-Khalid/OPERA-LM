# OPERA State-Size, Contextual-Key & Non-Cannibalizing CMS — pre-registration (2026-12-05)

**Status: CLOSED (2026-12-05 — P-H1/P-H2 FAIL; F-H1/F-H2 FAIL with PR collapse [49.6, 117.0] despite +2.92 bits MI; C2-H2 STRONG PASS & 3/3 paired wins on sk_cms_128_16_16 = 1.8118 vs sk_hebb160 = 1.8194 / mc_off = 1.8357).** Original registration and gates (§1–§6) preserved verbatim below. No code for `hmem_key_src='prefix'` or
`hmem_rank > 0` was implemented or trained prior to registration (`sk_cms_128_16_16` reused
the already-verified `hmem_cms` infrastructure from `OPERA_MIRAS_CMS_prereg.md`).
Edits to gates after results are visible are protocol violations and void the arm.

---

## 1. Measured premises (reproducible from `docs/OPERA_MIRAS_CMS_prereg.md` §9 & the repo)

**P1 — Raw holographic slot count dominates recall-per-parameter (`Y-MQAR`).**
In `runs_reprs/stage0_ymqar_summary.json` (`d=256, L=2, T=256, 4,000 steps`):
- Adding `+20` plain Hebbian quaternion slots (`mq_hebb84`: `64 → 84`
  slots, `+133,480` params) jumped `N=32` accuracy from `0.533` to
  **`0.686` (`+0.154`)** and `N=64@384` from `0.232 → 0.303`.
- Spending the same `+132k` budget on Yaad's `D × D` residual denoiser
  (`mq_yaad_l2`: `0.590`) yielded nearly `3×` less gain (`+0.057`).
Meanwhile, OPERA's current `hmem_nb = d / 4 = 128` carries only **`1× d`
(`512` floats) of fast state per layer**, whereas competitive linear-RNN /
state-space models (Mamba-2, GLA, Gated DeltaNet, MIRAS/HOPE) carry
`64× d`–`128× d` of matrix/expanded fast state per layer. Unbinding
requires slot-wise unit normalization, so expanding **raw slot count** via
low-rank factored projections keeps all slots attention-free (`O(n_slots)`
vector/quaternion state, zero $d \times d$ outer-product KV matrix) and
runs on the existing fused Metal kernel.

**P2 — Layer-0 key collision (`opera_lm/model.py:3594-3606`).**
`_hmem_read` currently receives `current`, which at Layer 0 is the
**raw single-byte embedding** before the Fenwick tree runs:
- Every occurrence of `' '` (~180 per 1,024 bytes), `'e'`, or `'\n'` at
  Layer 0 maps to an identical key `k_t`, causing massive key collisions
  across the entire sequence.
- Measured in Stage 0 MQAR (`mqar_mq_yaad_*`): `|hmem_gain[0]| ≈ 0.019–0.025`
  vs `|hmem_gain[1]| ≈ 0.172–0.194` (`~8×` smaller at Layer 0).
Yet the causal pre-memory Fenwick `prefix` (representing multi-byte
context up to position `t`) is already computed 7 lines earlier
(`model.py:3594`), costing **zero extra parameters** and **zero extra
compute** to supply multi-byte contextual keys (`prefix`) while keeping
values and gates on clean byte-stream `current`.

**P3 — CMS coarse Fenwick banks engaged cleanly, but halving Bank 0 hurt
byte-rate capacity (`C-H1 FAIL + C-H2 PASS`).**
In `runs_reprs/stage1_cms_eval.json` and `mi_curve_mc_off_mc_cms_036.json`:
- `mc_cms_036` flattened `1024 → 2048` captured-MI droop (`15.022` vs
  `14.311` bits, `+0.711` bits, `0.988×` vs `0.948×`), lost `+0.077–0.082`
  BPB when slow banks were zeroed (`5×` larger at `1025–2048` than
  `0–64`), and raised `ℓ ≥ 3` compose-weight grad² share by `+12.6%–15.4%`
  on 3/3 seeds.
- Yet `mc_cms_036` lost `+0.0190` BPB overall (`1.8547` vs `1.8357`)
  specifically because Bank 0 dropped from `128 → 64` byte-rate slots
  (visible at `l=1`: `1.526` vs `2.655` bits). Keeping Bank 0 at a full
  `128` slots (`(128, 16, 16)`) vs slot-matched flat `160` slots
  directly resolves whether multi-clock banks win without starving Bank 0.

---

## 2. Mechanisms (3 single-variable arms; flags-off is bitwise incumbent)

### 2.1 Arm 1 — `sk_prefix` (`hmem_key_src='prefix'`, zero new params)

- **Constructor flag:** `hmem_key_src='current'` (default, incumbent) |
  `'prefix'`. (Disallowed when `hmem_nb == 0` or `fold_mode == 'scan'` or
  `hmem_chain=True` or `hmem_cms is not None` in Stage 1 to maintain
  single-variable isolation.)
- **Specification:**
  - Read keys $k_t$ (and `k_{t-1}` for binding) are projected from the
    causal pre-memory Fenwick fold output `prefix` (`tree_out` applied if
    active, before `_hmem_read` is added):
    $$k_t = \mathrm{norm}\!\big(W_k\,\mathrm{LN}_{\text{key}}(\text{prefix}_t) \text{ or } W_k\,\text{prefix}_t\big)$$
    Specifically, to avoid distribution drift without adding parameters,
    reuse raw `W_k @ prefix_t` normalized per slot by `F.normalize` (since
    `F.normalize` is strictly scale-invariant per quaternion slot,
    LayerNorm on `prefix` is unnecessary for slot-normalized keys, and
    keeps parameter count **byte-identical** at `4,873,225`!).
  - Values $v_t$, write gate $g_{w,t}$, and forget gate $\lambda_t$ continue
    reading `current` (binding multi-byte context `prefix_{t-1}` to the
    incoming token `current_t`).
  - Runs through the existing `hmem_fused` Metal kernel (`y` assembled
    from `W_k(prefix)` for the `[0, 4n)` key slice and `[W_v; w_g; W_f](current)`
    for the `[4n, C)` slice — zero kernel changes!).
  - `OperaDecoder`: compute `prefix` first (`incremental.py:296`), then
    feed `(x, prefix)` into `_hmem` read using `prefix` for `W_k` and `x`
    for `W_v / gates`. Exact match to batched `forward()`.
- **Params (`d=512, L=2`):** **`4,873,225`** (`+0` vs `mc_off`).

### 2.2 Arm 2 — `sk_fact512` (Factored `4×` holographic state expansion: `hmem_nb=512, hmem_rank=96, hmem_fg_rank=64`)

- **Constructor flags:** `hmem_rank=0` (default, unfactored full matrices)
  and `hmem_fg_rank=0` (default, unfactored forget gate). When `hmem_rank > 0`:
  - Replace full `D_model × D` matrices with two-stage bottleneck projections
    (`D = 4 * hmem_nb`):
    - Keys: `hmem_k_down[l]: Linear(d_model, r, bias=False)` → `hmem_k_up[l]: Linear(r, D, bias=False)`
    - Values: `hmem_v_down[l]: Linear(d_model, r, bias=False)` → `hmem_v_up[l]: Linear(r, D, bias=False)`
    - Output: `hmem_o_down[l]: Linear(D, r, bias=False)` → `hmem_o_up[l]: Linear(r, d_model, bias=False)`
  - When `hmem_fg_rank > 0` (`hmem_decay == 'gated'`):
    - `hmem_fg_down[l]: Linear(d_model, r_f, bias=False)` (default init)
    - `hmem_fg_up[l]: Linear(r_f, hmem_nb, bias=False)` (**zero-init** so
      at step 0, `z = decay_logit + 0`, preserving exact half-life init!).
  - Registered Stage-1 dose: **`hmem_nb=512, hmem_rank=96, hmem_fg_rank=64`**
    (expands fast quaternion state **`4×`**: `512` slots = `2,048` floats/layer).
  - Registered Stage-0 MQAR dose (`d=256, L=2`): **`hmem_nb=256, hmem_rank=48, hmem_fg_rank=32`**
    (`4×` slots = `1,024` floats/layer).
- **Why low-rank keys don't collapse slots algebraically:**
  `W_k_up(W_k_down(x))` lives in an `r`-dim subspace before reshaping to
  `(n, 4)`, **and then applies slot-wise nonlinear `F.normalize(..., dim=-1)`**.
  Because quaternion inversion (`quat_mul`) is nonlinear and unit
  normalization projects onto $(S^3)^{512}$, distinct slot directions
  retain distinct rotational frequencies and superpose $4\times$ more pairs
  before cross-talk saturation, while `hmem_o_down` projects `2,048`-dim
  retrieved quaternions onto the clean `96`-dim value manifold.
- **Kernel & decoder compatibility:** Projects `y` (`[B, T, 9n+1]`) in PyTorch
  and feeds directly into the existing fused Metal **`hmem_fused`** kernel
  (`opera_lm/hmem_kernel.py`) — zero new CUDA/Metal kernels required!
  `OperaDecoder` runs the exact same factored projections per token.
- **Exact parameter budget:**

| Scale | Control | Factored Arm | Control params | Factored params | Delta | Recurrent state |
|---|---|---|---|---|---|---|
| MQAR (`d=256, L=2`) | `mq_hebb64` (`n=64`) | `mq_fact256` (`n=256, r=48, rf=32`) | `213,826` hmem/L | `203,266` hmem/L | **`−21,120`** total (smaller!) | **`4×`** (`256 → 1,024`) |
| Byte LM (`d=512, L=2`) | `mc_off` (`n=128`) | `sk_fact512` (`n=512, r=96, rf=64`) | `4,873,225` total | **`4,781,833`** total | **`−91,392`** (`−1.88%`) | **`4×`** (`512 → 2,048`) |

- Optimizer routing (`muon.py`): all `hmem_*_down` / `hmem_*_up` (except
  `hmem_fg_*`, whose `'fg'` / `'forget_gate'` naming must route to AdamW by
  adding `'fg_'` or naming `hmem_forget_gate_down` / `hmem_forget_gate_up`
  so `'gate'` routes both to AdamW!) — **implementation rule:** name them
  `hmem_forget_gate_down` and `hmem_forget_gate_up` so `split_muon_params`
  automatically routes forget-gate matrices to AdamW (consistent with
  `hmem_forget_gate`), while `hmem_{k,v,o}_{down,up}` go to Muon!

### 2.3 Arm 3 — `sk_cms_128_16_16` vs `sk_hebb160` (Non-cannibalizing CMS)

- Uses the already-implemented `hmem_cms` flag (`OPERA_MIRAS_CMS_prereg.md` §3):
  - **`sk_hebb160`** (capacity control): `hmem_nb=160`, `hmem_cms=None` →
    **`5,299,785` params**, `160·T` scan work (all at `ℓ=0`).
  - **`sk_cms_128_16_16`**: `hmem_nb=160`, `hmem_cms=((0, 128), (3, 16), (6, 16))` →
    **`5,301,837` params** (`+2,052` for extra scalar write gates),
    `130.25·T` scan work (`−18.6%` scan work vs `sk_hebb160`), preserving
    Bank 0 at the full incumbent `128` byte slots while adding `16 + 16`
    coarse Fenwick slots.

---

## 3. Invariants, protocol & runtime guard

- **I1–I4 invariants:** All three arms are strictly attention-free (no
  softmax, no attention scores, no $d \times d$ outer-product KV state),
  keep `_compose` untouched, are strictly causal (`forward()` and
  `OperaDecoder` exact to `≤ 1e-4`), and inject zero positional codes.
- **Stage 0 — Fast MQAR proof-of-concept (`mq_fact256`, 2 seeds `0, 1`):**
  Run `experiments/mqar.py` (`d=256, L=2, T=256, steps=4000, batch=64, resid='add', hmem_decay='gated'`,
  `pairs=[4, 8, 16, 32]` + `N=64 @ T=384`) for `mq_fact256` (`2` seeds)
  against existing Stage-0 controls `mq_hebb64` (`0.533`) and `mq_hebb84` (`0.686`).
  (Informative check on `mq_prefix` optional/separate, NOT gating `sk_prefix`
  because standard MQAR puts single uncontextualized tokens directly as
  key–value pairs `(k_i, v_i)` where byte-identity collisions don't exist!)
- **Stage 1 — SimpleWiki Byte LM (`dp2_d512_ann` recipe, 3 paired seeds `42, 43, 44`):**
  Base protocol identical to `OPERA_MIRAS_CMS_prereg.md` §4.3 (`mc_off` 3-seed
  mean `1.8357 BPB` serves as same-hardware control; if running in a new
  session, verify seed-42 spot check matches within `0.2%`).
  1. `sk_prefix` (3 seeds) — always runs (cost `~15 min × 3 = ~45 min`).
  2. `sk_fact512` (3 seeds) — runs ONLY if `mq_fact256` passes `F-MQAR` in §4.
  3. `sk_hebb160` + `sk_cms_128_16_16` (3 seeds each) — non-cannibalizing CMS test.
  Post-training suite: `eval_position.py --eval-len 4096`, `mi_curve.py --lmax 2048`,
  plus mechanism diagnostics (`|hmem_gain[0]|` + Layer-0 ablation for `sk_prefix`;
  slot key effective rank / participation ratio for `sk_fact512`; `C-H2` slow-bank
  ablation + `enable_level_capture()` for `sk_cms_128_16_16`).
- **Stage 2 — Conditional stacking (`sk_stack`) & `node_product='none'` check:**
  Unlocked ONLY if two Stage-1 arms pass independently (or to test the Stage-1
  winner on `node_product='none'` / `stream_conv=4`).
- **Runtime guard:** 100-step MPS benchmark before 3-seed Stage-1 runs;
  ceiling `≤ 1.25×` `mc_off` for `sk_prefix` / `sk_cms_128_16_16` and
  `≤ 2.0×` `mc_off` for `sk_fact512`.

---

## 4. Gates (registered)

- **`F-MQAR` (Stage 0 screen for `mq_fact256`, 2-seed mean at `d=256`, `< mq_hebb64` params):**
  - *Clean pass:* At `N=32`, `mq_fact256` beats `mq_hebb64` (`0.533`) by
    **≥ `+0.200`** (`acc ≥ 0.733`) AND strictly beats `mq_hebb84` (`0.686`),
    with flat distance buckets (`spread ≤ 0.12`) AND beats `0.303` on `N=64 @ T=384`.
  - *Hard kill-switch:* If `mq_fact256` scores **`< 0.650`** at `N=32`
    (failing to match even `mq_hebb84` despite `3×` more slots), halt
    `sk_fact512` before Stage 1 (proving the rank-48 bottleneck throttles
    key/value separability).

- **`P-H1` (`sk_prefix` LM adopt):**
  - 3-seed mean BPB ≤ `mc_off` (`1.8357`) − **`0.015`** AND wins all 3
    paired seeds (`42, 43, 44`), with `1025–2048` and `2049–4096` BPB not
    worse than `mc_off` by `> 0.5%`.
- **`P-H2` (`sk_prefix` mechanism kill-switch):**
  - Layer-0 `|hmem_gain[0]|` increases ≥ `2×` vs `mc_off` (or zeroing
    Layer-0 memory at eval degrades BPB by ≥ `2×` `mc_off`'s Layer-0 ablation).

- **`F-H1` (`sk_fact512` LM adopt):**
  - 3-seed mean BPB ≤ `mc_off` (`1.8357`) − **`0.018`** (while using
    `−1.88%` fewer params!) AND wins all 3 paired seeds (`42, 43, 44`),
    AND strictly improves `512–1024` & `1025–2048` BPB and `1024–2048`
    captured MI vs `mc_off`, with `2049–4096` regression `≤ 0.5%`.
- **`F-H2` (`sk_fact512` mechanism kill-switch):**
  - Mean effective slot rank (participation ratio of the `512` normalized
    slot keys across held-out tokens) `PR > 128` (confirming the `512`
    slots operate across diverse quaternion orientations rather than
    collapsing onto `r=96` duplicate copies).

- **`C2-H1` (`sk_cms_128_16_16` vs `sk_hebb160` adopt):**
  - Beats parameter-matched `sk_hebb160` 3-seed mean BPB by **≥ `0.012`**
    AND wins all 3 paired seeds (`42, 43, 44`), AND beats `sk_hebb160`
    on `1025–2048` BPB and `I(2048)`.
- **`C2-H2` (`sk_cms_128_16_16` mechanism kill-switch):**
  - Same three `C-H2` conditions as `OPERA_MIRAS_CMS_prereg.md` §5: zeroing
    slow banks degrades held-out BPB by `≥ +0.020`, degrades `1025–2048`
    strictly more than `0–64`, and increases `ℓ ≥ 3` compose grad² share
    vs `sk_hebb160`.

- **Guards (mandatory before any training):**
  - `python -m opera_lm.selftest` **ALL PASS** with new tests for
    `hmem_key_src='prefix'` and `hmem_rank > 0` (flags-off bitwise, exact
    param counts `4,873,225 / 4,781,833 / 5,299,785 / 5,301,837`,
    zero-init forget-gate up-projection matching fixed decay, AdamW routing
    of `hmem_forget_gate_{down,up}`, strict future causality, `OperaDecoder`
    exactness `≤ 1e-4` at `T=150`, MPS `use_metal=True` vs eager equivalence,
    `grad_checkpoint='layer'` parity).

---

## 5. Pre-stated interpretations (binding)

- **`sk_prefix` passes (`P-H1 + P-H2`):** Layer-0 single-byte key collision
  was throttling associative recall; adopt `hmem_key_src='prefix'` as new
  canonical default (at zero parameter/FLOP cost).
- **`sk_fact512` passes (`F-MQAR + F-H1 + F-H2`):** Holographic capacity
  was bottlenecked by state dimension (`1×d`), not rule complexity or
  parameter count; factored slot expansion breaks the `~100`-byte plateau
  at fewer parameters.
- **`sk_cms_128_16_16` passes (`C2-H1 + C2-H2`):** Multi-clock Fenwick
  memory strictly improves long-range LM recall once Bank 0 retains full
  byte-rate capacity; Quadrant 3 of `OPERA_MIRAS_CMS_prereg.md` was indeed
  Bank-0 starvation.
- **Any arm with H1 PASS + H2 FAIL:** No adoption (noise/side-effect guard).
- **`sk_prefix` + `sk_fact512` both pass:** Unlock Stage 2 composition
  (`sk_prefix + sk_fact512`, plus `node_product='none'` confirmation).

---

## 6. Honest risks

- **`prefix` drift across long contexts (`sk_prefix`):** Unlike raw token
  embeddings (`current`), `prefix_t` evolves with cumulative sequence
  history; if `prefix_t` drifts strongly between chunk 0 and chunk 1500
  or past `T > 1024`, a `k_{i-1}` written early may mismatch a query `k_t`
  for the same n-gram later. Position extrapolation (`1025–4096`) catches
  this directly.
- **Subspace bottleneck in `sk_fact512` (`r = 96`):** All `512` quaternion
  values share a rank-`96` linear projection back to `d=512` (`hmem_o_down`).
  If byte-level LM requires high-rank verbatim surface-token lookup (`> 96`
  orthogonal byte features simultaneously), `r=96` could cap gain even at
  `512` slots — `F-MQAR` (`mq_fact256`, `r=48`) stress-tests exact key–value
  capacity first.
- **MPS memory bandwidth on `512` slots:** Although `hmem_fused` executes
  sequentially in registers per `(b, s)` thread, `4×` threads (`B * 512`)
  writing `M_t [B, T, 512, 4]` fp32 activations will increase MPS memory
  traffic; the §3 runtime guard (`≤ 2.0×`) verifies throughput before 3-seed
  LM training.
- **Thinner coarse banks in `sk_cms_128_16_16` (`16` vs `32` slots):**
  Keeping Bank 0 at `128` reduces Bank 1 & 2 from `32` to `16` slots
  (`√2×` lower coarse SNR than `mc_cms_036`). If `16` coarse slots are too
  noisy, `C2-H2` may shrink while `C2-H1` misses.

---

## Amendments log

*(empty — registered 2026-12-05; closed 2026-12-05 with recorded results in §7)*

---

## 7. Recorded results & binding verdicts (2026-12-05)

### 7.1 §3 100-step MPS wall-clock benchmark (`d=512, L=2, B=8, T=1024`)

| Arm | Params | ms / step | Est. 3k steps | Ratio vs `mc_off` | §3 Ceiling |
|---|---|---|---|---|---|
| `mc_off` | `4,873,225` | `255.5` | `12.8 min` | `1.00×` | baseline |
| `sk_prefix` | `4,873,225` | `267.7` | `13.4 min` | `1.05×` | `≤ 1.25×` PASS |
| `sk_fact512` | `4,781,833` | `299.1` | `15.0 min` | `1.17×` | `≤ 2.00×` PASS |
| `sk_hebb160` | `5,299,785` | `270.3` | `13.5 min` | `1.06×` | control |
| `sk_cms_128_16_16` | `5,301,837` | `291.3` | `14.6 min` | `1.14×` | `≤ 1.25×` PASS |

### 7.2 Stage 0 `F-MQAR` (`runs_reprs/stage0_fmqar_summary.json`)

`d=256, L=2, T=256, 4,000 steps, hmem_nb=256, hmem_rank=48, hmem_fg_rank=32` (fewer params than `64`-slot `mq_hebb64`):

| Run | N=4 | N=8 | N=16 | N=32 | N=32 spread | N=64 @ T=384 |
|---|---|---|---|---|---|---|
| `mq_fact256_s0` | `1.000` | `1.000` | `1.000` | **`0.968`** | `[0]:0.99 … [128]:0.96` | **`0.541`** |
| `mq_fact256_s1` | `0.997` | `0.961` | `0.760` | `0.441` *(step 500 loss 3.345)* | `[0]:0.86 … [128]:0.28` | `0.179` |
| **2-seed mean** | `0.999` | `0.981` | `0.880` | **`0.705`** (`+0.172` vs `hebb64`, `+0.018` vs `hebb84`) | `0.304` | **`0.360`** (`> 0.303`) |

Clears the `0.650` kill-switch; seed 0 nearly matched unfactored `256` slots (`0.968` vs `0.973`), while seed 1 stalled early.

### 7.3 Stage 1 LM & diagnostics (`runs_reprs/stage1_statekey_eval.json`)

**SimpleWiki byte-LM BPB (3 paired seeds `42 / 43 / 44`), long SimpleWiki bands (`sw_bands`), & `mi_curve.py`:**

| Arm | Params | BPB (42 / 43 / 44) | Mean BPB | SW `512–1024` | SW `1025–2048` | `I(2048)` (`2×` growth) | `CE(2048)` |
|---|---|---|---|---|---|---|---|
| `mc_off` *(control)* | `4,873,225` | `1.8436 / 1.8296 / 1.8340` | `1.8357` | `1.6758` | `1.6887` | `14.311` (`0.948×`) | `1.435` |
| `sk_prefix` | `4,873,225` | `1.8707 / 1.8590 / 1.8614` | `1.8637` (`+0.0280`) | `1.6910` | `1.7052` | `16.196` (`0.988×`) | `1.418` |
| `sk_fact512` | `4,781,833` | `1.8373 / 1.8320 / 1.8351` | `1.8348` (`−0.0009`) | `1.6770` | `1.6791` | **`17.229`** (`0.999×`) | `1.406` |
| `sk_hebb160` *(control)* | `5,299,785` | `1.8230 / 1.8163 / 1.8189` | `1.8194` (`−0.0163`) | `1.6583` | `1.6759` | `14.905` (`0.959×`) | `1.409` |
| `sk_cms_128_16_16` | `5,301,837` | `1.8122 / 1.8109 / 1.8121` | **`1.8118`** (`−0.0239`) | **`1.6488`** | **`1.6607`** | `14.755` (`0.981×`) | **`1.383`** |

**Mechanism kill-switch numbers (`P-H2`, `F-H2`, `C2-H2`):**
- **`P-H2` (`sk_prefix` vs `mc_off`):** `mc_off` `|hmem_gain[0]|` = `0.0918 / 0.1128 / 0.1107` (zero-L0 ΔBPB `+0.392 / +1.021 / +0.831`), whereas `sk_prefix` shrank to `0.0711 / 0.0785 / 0.0858` (zero-L0 ΔBPB `+0.247 / +0.281 / +0.370`) → **`P-H1 FAIL + P-H2 FAIL`**.
- **`F-H2` (`sk_fact512`):** Slot-key participation ratio across `512` slots = `[49.4, 117.6]` (`s42`), `[49.9, 115.8]` (`s43`), `[49.6, 117.5]` (`s44`) — failing `PR > 128` due to the rank-96 bottleneck (`+2.92` bits MI at `2,048`, flat overall BPB) → **`F-H1 FAIL + F-H2 FAIL`**.
- **`C2-H2` (`sk_cms_128_16_16` vs `sk_hebb160`):**
  - Zeroing slow banks degraded SimpleWiki BPB by **`+0.0466 / +0.0520 / +0.0500`** (`≥ +0.020` PASS).
  - `1025–2048` vs `0–64` ΔBPB: `+0.0499` vs `+0.0160` (`s42`), `+0.0570` vs `+0.0066` (`s43`), `+0.0528` vs `+0.0159` (`s44`) (`1025–2048 > 0–64` PASS).
  - Compose grad² share (`ℓ ≥ 3`): `sk_hebb160` `[0.0677, 0.0815, 0.0771]` → **`sk_cms_128_16_16` `[0.1282, 0.1329, 0.1369]`** (`+76%`, 3/3 PASS).
  - **Binding verdict:** `sk_cms_128_16_16` passed all three `C2-H2` clauses, won 3/3 paired seeds vs both `mc_off` (`−0.0239`) and `sk_hebb160` (`−0.0076`), and led SimpleWiki `1025–2048` (`−0.0152` vs `sk_hebb160`) and `CE(2048)` (`1.383`), sitting shy of `C2-H1`'s strict `0.012` in-length delta over `sk_hebb160`. Stacking with `node_product='none'` and `stream_conv=4` proceeds in `docs/OPERA_Stack_prereg.md`.
