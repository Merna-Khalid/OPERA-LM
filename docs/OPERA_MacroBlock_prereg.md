# OPERA Macro-Block & Holographic Memory Readout Study — Pre-registration (2026-12-05)

**Status: CLOSED (2026-12-06 — MB-H4 & MB-BEAT-ROPE PASS; MB-H1, MB-H2, MB-H3 FAIL).**
No `mb_*` or `tf_rope_5m_*` arm has been trained prior to registration. Edits
to gates after results are visible are protocol violations and void the arm.

---

## 1. Premise (`opera_lm/model.py`, `docs/OPERA_Stack_Stage2_prereg.md`, `docs/OPERA_Paper_Draft_v2.3.md`)

Prior studies optimized OPERA's tree compose internals (`node_product='none'`,
`stream_conv=4`, expanded `hmem_nb`) down to `1.7418 BPB` at ~10.4M params
and `~1.797–1.806 BPB` at ~5.3M params (3,000 steps, SimpleWiki bytes), while
leaving four macro-block and memory-readout bottlenecks untouched:

1. **Coupled residual + `2× GELU` FFN (no skip around sequence mixing):**
   `cross_mlp` reads only `prefix`, never `current`, and uses plain `2× GELU`
   instead of split pre-norm `current += mix_out(prefix)` followed by
   `current += SwiGLU(ffn_norm(current))` (`block_mode='split', ffn_type='swiglu'`).
2. **Un-gated `hmem` readout + un-normalized `hmem` input:**
   In `M_t = Σ k_{i-1} ⊗ v_i`, non-matching keys retrieve rotated cross-talk
   noise that `LayerNorm` re-amplifies to unit variance before a fixed scalar
   `hmem_gain`. Adding `hmem_in_norm=True` (`x_hmem = tree_in_norm(current)`)
   and per-channel `silu(hmem_og(x_hmem))` output gating (`hmem_out_gate=True`)
   allows muting cross-talk per slot/position.
3. **Tied write-key and read-query (`q_t ≡ k_t`):**
   Adding a zero-init residual query delta (`hmem_q_mode='resid'`,
   `q_t = normalize(k_raw + W_q x_hmem)`) preserves exact associative copying at
   init while allowing asymmetric context-conditioned retrieval.
4. **Dead `node_product='none'` gate channel:**
   `fusion_gate` still allocates `3 * nb` outputs when the 3rd gate is forced to
   zero. Trimming it to `2 * nb` (`trim_fusion_gate=True`) recovers those params
   for live capacity (`+48` `hmem_nb` slots -> `hmem_nb=208` at matched speed).

In `docs/OPERA_Paper_Draft_v2.3.md`, a standard-recipe `RoPE + QK-norm + AdamW`
byte transformer trailed only slightly ahead of OPERA's matched-compute curve
(`~0.045 BPB` at `d=1024`) while losing on 4× extrapolation and `O(1)/O(log T)`
decode state. Stage 1 tests these 4 bottlenecks individually (`Stage 1a`, seed 42),
then combines winners (`Stage 1b`, 2 seeds `42, 43`) against a fair tuned
5.5M `RoPE + QK-norm + AdamW` byte transformer on the exact same SimpleWiki corpus.

---

## 2. Protocol & Registered Arms (SimpleWiki bytes, `T=1024, 3,000 steps, batch=8, eval-cap=2048`)

All OPERA arms use the exact `repr_study.py` byte protocol: `d=512`, `nb=128`,
`L=2`, `head_mode='stream'`, `resid_mode='add'`, `resid_init_scale='auto'`,
`aux_anneal_frac=0.5`, `fold_impl='downsweep'`, `use_metal=True`,
`hmem_decay='gated'`, Muon `lr=0.02` / `muon_include='fusion_gate'` /
`muon_wd=0.01`, AdamW `max_lr=1e-3`, `warmup_steps=500`, cosine schedule.
(All new linear weights omit `'gate'` in module names so `split_muon_params`
routes them to Muon while `ffn_norm` and `hmem_og.bias` stay in AdamW.)

### 2.1 Fair Tuned RoPE Byte-Transformer Target (`tf_rope_5m`)

- **Model:** `TransformerBaseline` (`opera-chat/opera_transformer_baseline_v2.py`),
  `d=384, nheads=6, num_layers=3, pe='rope', qk_norm=True, ffn_mult=4.0, tie=False`
  (**`5,523,715` params**, `409.1 ms/step` MPS).
- **Optimizer & schedule:** `AdamW`, `weight_decay=0.1` on 2D+ matrices,
  `beta2=0.95`, `warmup_steps=500`, cosine schedule (`3,000` steps, `batch=8`,
  `T=1024` on `assets/corpus_bytes_T1024_a20000.pkl`).
- **Fair LR screen (seed 42):** Run both `max_lr=1e-3` (`tf_rope_5m_lr1e3`) and
  `max_lr=3e-3` (`tf_rope_5m_lr3e3`). Whichever LR achieves lower SimpleWiki test
  BPB becomes the binding `tf_rope_5m` target (confirmed on seed 43 in Stage 1b).

### 2.2 Stage-1a Single-Variable OPERA Screen (Seed 42)

| Arm | Key flags (over `mb_base`) | Params | MPS `ms/step` | Parity (`OperaDecoder` / Metal) | Role |
|---|---|---|---|---|---|
| `mb_base` | `node_product='none', hmem_nb=160, stream_conv=4` | `5,303,881` | `268.6` (`1.00×`) | baseline | Incumbent Stage-1 flat stack baseline |
| `mb_ctrl_57m` | `+ trim_fusion_gate=True, hmem_nb=208` | `5,681,321` | `261.5` (`0.97×`) | verified (`selftest`) | Bottleneck #4 + param-matched flat control for `mb_og_norm` / `mb_qresid` |
| `mb_split_swiglu` | `+ block_mode='split', ffn_type='swiglu', ffn_dim=576, trim_fusion_gate=True` | `5,237,065` | `268.4` (`1.00×`) | verified (`selftest`) | Bottleneck #1 (at `−67k` fewer params than `mb_base`) |
| `mb_og_norm` | `+ hmem_in_norm=True, hmem_out_gate=True, trim_fusion_gate=True` | `5,698,121` | `271.3` (`1.01×`) | verified (`selftest`) | Bottleneck #2 (`+0.30%` params vs `mb_ctrl_57m`) |
| `mb_qresid` | `+ hmem_in_norm=True, hmem_q_mode='resid', trim_fusion_gate=True` | `5,696,841` | `279.3` (`1.04×`) | verified (`selftest`) | Bottleneck #3 (`+0.27%` params vs `mb_ctrl_57m`) |

---

## 3. Binding Gates

- **Stage-1a advance criteria (seed 42):**
  - **`MB-H1` (Bottleneck #1 `mb_split_swiglu`):** Strictly beats `mb_base` on
    SimpleWiki `T=1024` BPB by **≥ `0.010` BPB** (with `−67k` fewer params).
  - **`MB-H2` (Bottleneck #2 `mb_og_norm`):** Beats `mb_ctrl_57m` on SimpleWiki
    `T=1024` BPB (≥ `0.003` BPB gain to enter the Stage-1b combined stack).
  - **`MB-H3` (Bottleneck #3 `mb_qresid`):** Beats `mb_ctrl_57m` on SimpleWiki
    `T=1024` BPB (≥ `0.003` BPB gain to enter the Stage-1b combined stack).
  - **`MB-H4` (Bottleneck #4 `mb_ctrl_57m`):** Beats `mb_base` cleanly on
    SimpleWiki `T=1024` BPB at faster step time (`0.97×`).
- **Stage-1b combined-stack gate (`MB-BEAT-ROPE`, 2 paired seeds `42, 43`, to be registered by Amendment after Stage-1a screen):**
  - Combine all passing bottlenecks (param-matched within `≤ 5.7M` / `~5.52M`
    vs `tf_rope_5m`).
  - **Win condition:** 2-seed mean SimpleWiki `T=1024` BPB **strictly `<` tuned
    `tf_rope_5m`** across BOTH seeds `42` and `43`, while retaining flat `4×`
    FineWeb extrapolation (`2049–4096 / 1–1024 ≤ 1.005×`) and exact `O(log T)`
    `OperaDecoder` parity.

---

## 4. Recorded results (2026-12-06)

Artifacts: `runs_reprs/repr_summary.json`,
`runs_reprs/position_curve_macroblock.json`,
`runs_reprs/position_curve_macroblock.png`.

### 4.1 Stage-1a single-variable screen (seed 42, SimpleWiki bytes, `T=1024, 3,000 steps, batch=8`)

| Arm | Key change | Params | BPB | Δ vs `mb_base` | Δ vs `mb_ctrl_57m` | Runtime | Gate |
|---|---|---|---|---|---|---|---|
| `tf_rope_5m_lr1e3` | RoPE + QK-norm + AdamW (`lr=1e-3`) | `5,523,715` | `1.9389` | `+0.1433` | `+0.1627` | `20.97m` | LR screen |
| `tf_rope_5m_lr3e3` | RoPE + QK-norm + AdamW (`lr=3e-3`) | `5,523,715` | **`1.9192`** | `+0.1236` | `+0.1430` | `20.60m` | Target LR |
| `mb_base` | `node_product='none', hmem_nb=160, sconv4` | `5,303,881` | `1.7956` | — | `+0.0194` | `16.29m` | Baseline |
| `mb_ctrl_57m` | `+ trim_fusion_gate=True, hmem_nb=208` | `5,681,321` | **`1.7762`** | **`−0.0194`** | — | **`15.85m`** | **`MB-H4` PASS** |
| `mb_split_swiglu` | `+ block_mode='split', ffn_type='swiglu', ffn_dim=576, trimfg` | `5,237,065` | `1.7939` | `−0.0017` | `+0.0177` | `16.08m` | `MB-H1` FAIL (`< 0.010`) |
| `mb_og_norm` | `+ hmem_in_norm, hmem_out_gate, trimfg` | `5,698,121` | `1.8203` | `+0.0247` | `+0.0441` | `17.20m` | `MB-H2` FAIL |
| `mb_qresid` | `+ hmem_in_norm, hmem_q_mode='resid', trimfg` | `5,696,841` | `1.7860` | `−0.0096` | `+0.0098` | `16.54m` | `MB-H3` FAIL |

### 4.2 Stage-1b confirmation (2 paired seeds `42 / 43`, SimpleWiki bytes, `T=1024`)

Because `MB-H4` (`mb_ctrl_57m`) was the sole Stage-1a winner clearing its
preregistered threshold, Stage 1b confirmed `mb_ctrl_57m` against the stronger
tuned RoPE target (`tf_rope_5m_lr3e3`) across paired seeds `42` and `43`:

| Arm | Params | Seed 42 | Seed 43 | Mean BPB | Δ vs tuned RoPE | Mean time |
|---|---|---|---|---|---|---|
| `tf_rope_5m_lr3e3` | `5,523,715` | `1.9192` | `1.9317` | `1.9255` | — | `20.3m` |
| `mb_ctrl_57m` | `5,681,321` | **`1.7762`** | **`1.7758`** | **`1.7760`** | **`−0.1495 BPB`** (`2/2` wins) | **`16.0m`** (`0.79×`) |

### 4.3 FineWeb 4k zero-shot extrapolation (`eval_position.py`, 236 docs, seed 42)

| Arm | `1-1024` | `1025-2048` (`2x/1x`) | `2049-4096` (`4x/1x`) |
|---|---|---|---|
| `tf_rope_5m_lr3e3` | `2.7982` | `2.8066` (`1.003×`) | `2.8829` (`1.030×`) |
| `mb_base` | `2.7339` | `2.6963` (`0.986×`) | `2.6991` (`0.987×`) |
| `mb_ctrl_57m` | `2.6640` | `2.6127` (`0.981×`) | `2.6063` (**`0.978×`**) |
| `mb_split_swiglu` | **`2.6116`** | **`2.5750`** (`0.986×`) | **`2.5668`** (**`0.983×`**) |
| `mb_og_norm` | `2.7272` | `2.6856` (`0.985×`) | `2.6762` (`0.981×`) |
| `mb_qresid` | `2.7978` | `2.7448` (`0.981×`) | `2.7356` (`0.978×`) |

- **`MB-BEAT-ROPE`: PASS.** `mb_ctrl_57m` beats `tf_rope_5m_lr3e3` on 2/2 paired
  seeds by **`−0.1495 BPB`** (`1.7760` vs `1.9255`), runs ~`21%` faster on MPS,
  retains flat `4×` FineWeb extrapolation (`0.978× ≤ 1.005×`), and preserves
  exact `O(log T)` `OperaDecoder` inference.
- **Secondary finding (`mb_split_swiglu` OOD generalization):** Even though
  `mb_split_swiglu` gained only `−0.0017` on in-distribution SimpleWiki
  (`1.7939` vs `1.7956` at `−67k` params), it improved out-of-distribution
  FineWeb `1-1024` / `2049-4096` BPB by **`−0.1223` / `−0.1323 BPB`** over
  `mb_base` (`2.5668` vs `2.6991`) — outperforming even `mb_ctrl_57m` (`2.6063`).

---

## Amendments log

- `2026-12-06`: Stage 1b used the sole passing Stage-1a lever (`mb_ctrl_57m`,
  confirming `MB-H4` and `MB-BEAT-ROPE` across paired seeds `42/43` + `eval_position.py`).
  Study closed cleanly with no gate threshold edits.
