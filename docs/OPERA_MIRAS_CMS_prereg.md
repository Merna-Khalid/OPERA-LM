# OPERA-Yaad & OPERA-CMS — pre-registration (2026-12-04)

**Status: CLOSED (2026-12-05 — Stage 0 Yaad failed clean pass vs param-matched control; Stage 1 CMS landed in §6.2 Quadrant 3: C-H1 FAIL + C-H2 PASS).** Original registration and gates (§1–§8) preserved verbatim below. No code for either arm was implemented or trained prior to registration. Edits to gates after results are visible are protocol violations and void the arm.

**Theoretical references (stored outside the git repository):**
- **MIRAS** — Behrouz et al., *MIRAS: Scaling Deep Learning to Sequence
  Lengths Beyond Limits via Attentional Bias and Retention*,
  `arXiv:2504.13173` (`../papers/2504.13173v1.pdf`; Eqs. 8, 15, 26, 28).
- **Nested Learning** — Behrouz et al., *Nested Learning: The Illusion
  of Deep Learning Architectures*, NeurIPS 2025, `arXiv:2512.24695`
  (`../papers/2512.24695v1.pdf`; Eqs. 70–74).

---

## 1. Measured premises & theoretical grounding (reproducible from the repo)

**P1 — Non-selective Hebbian writes cap retrieval SNR
(`docs/OPERA_Paper_Draft_v2.3.md` §3.4).**
OPERA's quaternion holographic memory (`opera_lm/model.py:2228-2295`,
`opera_lm/hmem_kernel.py`) runs an additive Hebbian update per slot $s$:
$$M_{t,s} = \lambda_{t,s} M_{t-1,s} + g_{w,t}\,(k_{t-1,s} \otimes v_{t,s}),
\qquad
r_{t,s} = \bar{k}_{t,s} \otimes M_{t,s},
\qquad
o_t = \gamma_l\,W_o\,\mathrm{LN}(r_t),$$
with $\gamma_l = 0$ at initialization. On the trained byte model, the
write gate is nearly always open (mean `0.66`, `79%` of positions above
`0.5`, ~`670` effective writes per `1,024` bytes). With $n_b = 128$
slots, holographic retrieval SNR scales as $\sqrt{n_b / \text{writes}}$
and falls from `~1.4` at 64 writes to $\sqrt{128 / 670} \approx 0.44$ by
byte 1,024.

**P2 — Current OPERA memory is MIRAS Eq. 8, and single-slot erasure
collapses — but cross-slot prediction does not.**
- **MIRAS equivalence:** Rewriting the additive update as one gradient
  descent step on an attentional bias objective gives
  $\mathcal{L}_{\text{Hebb}}(M; k_{t-1}, v_t) = -\langle \bar{k}_{t-1} \otimes M,\, v_t \rangle$,
  which is **MIRAS Eq. 8** (Hebbian dot-product bias + $\ell_2$
  forget-gate retention), the weakest recall rule in the MIRAS family.
- **Why within-slot delta rule collapses (Draft §3.4):** Because
  $\mathbb{H}$ is a 4-dimensional division algebra, unbinding any single
  unit slot ($|k_{t-1,s}|=1$) returns the slot's entire contents:
  $$M_{t-1,s} - k_{t-1,s} \otimes (\bar{k}_{t-1,s} \otimes M_{t-1,s})
  = M_{t-1,s} - (k_{t-1,s} \otimes \bar{k}_{t-1,s}) \otimes M_{t-1,s}
  = 0.$$
  Single-slot erase-then-write collapses algebraically to
  $(1-\beta) M_{t-1,s} + \beta (k_{t-1,s} \otimes v_{t,s})$, already
  subsumed by $(\lambda_{t,s}, g_{w,t})$.
- **Cross-slot escape (Arm 1 basis):** Suppose a reference state
  $M_{\text{ref}} = \sum_{j=1}^m k^{(j)} \otimes v^{(j)}$ holds $m$
  stored pairs across $n_b$ slots. Unbinding with $k_{t-1}$ gives
  $$u_{t,s} = \bar{k}_{t-1,s} \otimes M_{\text{ref},s}
  = v_{t,s}^{\text{stored}} + \eta_{t,s},$$
  where the superposed cross-talk $\eta_{t,s}$ is uncorrelated across
  slots $s = 1 \dots n_b$. Applying a **hollow** (zero $4\times 4$
  block-diagonal) cross-slot linear denoiser
  $W_{\text{pred},l}^{\text{hollow}}$ predicts slot $s$'s stored value
  $\hat{v}_{t,s}$ strictly from the *other* $n_b - 1$ slots
  $\{u_{t,s'} : s' \neq s\}$. Because $\eta_{t,s'}$ averages down by
  $\sim 1/\sqrt{n_b}$ across slots while correlated $v_{t,s'}^{\text{stored}}$
  projections reinforce coherently, $\hat{v}_{t,s}$ recovers
  $v_{t,s}^{\text{stored}}$ without triggering the single-slot identity
  $M_s - k_s \otimes (\bar{k}_s \otimes M_s) = 0$. Writing
  $k_{t-1} \otimes (v_t - \hat{v}_t)$ cancels redundant or stale values
  at matching keys while leaving other superposed items
  ($j \neq \text{hit}$) intact.

**P3 — Deep Fenwick nodes are gradient-starved and all 128 memory slots
tick at byte rate (`docs/OPEN_scale_tied_operator.md`, Nested Learning
Eq. 74).**
`build_tree` (`opera_lm/model.py:2375-2431`) already computes every
dyadic span tensor `levels[ℓ]` (`[B, floor(T / 2^ℓ), d]`), where
`levels[ℓ][:, j, :]` covers exact span $[j 2^\ell, (j+1) 2^\ell)$. Yet
deep levels suffer a `15:1` gradient imbalance
(`OPEN_scale_tied_operator.md`), while all `128` memory slots tick on
every byte ($\ell = 0$). Partitioning the same `128` slots across dyadic
Fenwick clocks $\mathcal{L} = (0, 3, 6)$ (periods $C_\ell = 2^\ell \in \{1, 8, 64\}$ bytes)
implements Nested Learning's Independent Continuum Memory System
(Eq. 74) inside OPERA's existing tree: coarse banks receive $2^\ell\times$
fewer writes, yielding an analytic $\sqrt{2^\ell}$ SNR gain (`~2.83×` at
$\ell=3$, `8×` at $\ell=6$) at matched total state $\mathcal{O}(d)$, and
opening a direct associative-recall gradient path back through deep
tree levels.

**P4 — Incumbent baselines & noise floor (`runs_reprs/repr_summary.json`,
`docs/OPERA_Paper_Draft_v2.3.md` §5.1).**
- **Primary LM incumbent (`dp2_d512_ann`):** Simple English Wikipedia
  bytes, `T=1024`, `d=512`, `nb=128`, `L=2`, `head_mode='stream'`,
  `resid_mode='add'`, `resid_init_scale='auto'` ($1/\sqrt{2L}$),
  `aux_anneal_frac=0.5`, `fold_impl='downsweep'`, `use_metal=True`,
  `hmem_nb=128`, `hmem_decay='gated'`, `node_product='quat'`,
  Muon `lr=0.02`, `muon_include='fusion_gate'`, `muon_wd=0.01`, `3,000`
  steps, batch `8`:
  - Parameters: **`4,873,225`**
  - Seeds 42 / 43 / 44 BPB: **`1.8416` / `1.8298` / `1.8353`**
  - 3-seed mean & sample std: **`1.8356 ± 0.0059` BPB** (`0.32%` CV)
  - MPS runtime: `15.4–30.4` min/run.
- **Disclosure of `node_product='none'` (`dp2_d512_ann_noprod`):**
  Same config with `node_product='none'` achieves `1.8183 / 1.8147 / 1.8130`
  (3-seed mean **`1.8153 ± 0.0027` BPB**). To avoid post-hoc baseline
  switching, **`dp2_d512_ann` (`quat`) is fixed as the single primary
  incumbent** (matching the paper's canonical architecture); `noprod` is
  reserved strictly as a post-adoption confirmation check in Stage 2,
  never to rescue a failed arm.
- **MQAR baseline (`experiments/mqar.py`, `d=256`, `L=2`, `T=256`):**
  - Fold only: `0.002` (`N=4`) / `0.003` (`N=8`) / `0.002` (`N=16`) / `0.002` (`N=32`)
  - `+ memory, 64 slots`: `0.998` / `0.988` / **`0.789`** / **`0.399`**
  - `+ memory, 256 slots`: `1.000` / `1.000` / `1.000` / `0.973`

---

## 2. Arm 1 — OPERA-Yaad (cross-slot residual + Pseudo-Huber surprise write)

### 2.1 Flags (default = incumbent; flags-off is bitwise incumbent)

- `hmem_rule`: `'hebbian'` (default, incumbent) | `'yaad_l2'` | `'yaad_huber'`
- `hmem_chunk`: `int = 16` (chunk size $b$ for MIRAS §5.4 parallel inner scan)

### 2.2 Exact mathematical specification (chunk-parallel over $b = 16$)

Let $D = 4\,n_b$, partition positions $t \in \{0, \dots, T-1\}$ into chunks
$c(t) = \lfloor t / b \rfloor$ with chunk-start index $t' = b \cdot c(t)$,
and set $M_{-1} = 0 \in \mathbb{H}^{n_b}$, $k_{-1} = 0 \in \mathbb{H}^{n_b}$.
Chunk boundaries fix a deterministic phase $t \bmod b$ (disclosed under
I1 in §4.1); $M_{t'-1}$ is the memory state entering chunk $c(t)$.

1. **Per-step parts (unchanged from `_hmem_parts` / `_hmem_lambda`):**
   $k_t \in \mathbb{H}^{n_b}$ (unit-normalized per slot), $v_t \in \mathbb{H}^{n_b}$,
   write gate $g_{w,t} \in (0, 1)$, forget gate $\lambda_t \in (0, 1)^{n_b}$.
2. **Parallel chunk-start unbinding (MIRAS §5.4 Eq. 28):**
   All tokens inside chunk $c(t)$ query the frozen chunk-start state
   $M_{t'-1}$ in parallel (implemented via chunked cumulative boundaries
   or a two-stage chunk-prefix scan with no sequential prediction dependency
   inside a chunk):
   $$u_t = \bar{k}_{t-1} \otimes M_{t'-1} \in \mathbb{H}^{n_b}.$$
3. **Hollow cross-slot denoiser (exact escape from §3.4):**
   Define fixed binary mask $M_{\text{hollow}} \in \{0, 1\}^{D \times D}$
   whose $n_b$ diagonal $4\times 4$ blocks are `0` and all off-diagonal
   blocks are `1`. In every forward pass (never via in-place weight
   clamping, so Muon orthogonalization and weight decay cannot leak into
   the diagonal):
   $$W_{\text{pred},l}^{\text{hollow}} = W_{\text{pred},l} \odot M_{\text{hollow}},$$
   $$\hat{v}_t = \alpha_l\,\mathrm{reshape}_{n_b \times 4}\!\Big(
   W_{\text{pred},l}^{\text{hollow}}\,\mathrm{RMSNorm}_{\text{pred},l}(\mathrm{vec}(u_t))
   \Big),$$
   where $\mathrm{RMSNorm}_{\text{pred},l}$ has learned gain (`weight`
   init `1.0`, no bias, so $u_t = 0 \implies \mathrm{RMSNorm}(0) = 0$ at
   chunk $c = 0$), and $\alpha_l \in \mathbb{R}$ is a learned scalar
   initialized to **`0.0`**.

   *Why not reuse $W_v W_o$?* In `OperaSpinorFenwickTree.forward`
   (`model.py:3525-3563`), `hmem_o` outputs into `prefix` (`cross_mlp`
   input basis) while `hmem_v` reads `current` (residual stream basis);
   the two linear spaces are misaligned, and reusing `hmem_o` would not
   guarantee zero $4\times 4$ block-diagonal self-erasure.

4. **Cross-slot innovation & 2-level MIRAS bias ablation (NOT a sweep):**
   $$e_t = v_t - \hat{v}_t \in \mathbb{H}^{n_b}.$$
   - **`yaad_l2`** (pure residual / $\ell_2$ cross-slot DeltaNet control):
     $$\tilde{e}_t = e_t.$$
     Because $\alpha_l = 0$ at init, `yaad_l2` is **bitwise identical to
     the Hebbian incumbent at step 0** (`e_t = v_t`).
   - **`yaad_huber`** (MIRAS Yaad Eqs. 15 & 26 — smooth Pseudo-Huber
     surprise clipping):
     $$\tilde{e}_t = \frac{e_t}{\sqrt{1 + \big(\kappa_t\,\|e_t\|_{\text{RMS}}\big)^2}},
     \qquad
     \|e_t\|_{\text{RMS}} = \sqrt{\frac{1}{n_b}\sum_{s=1}^{n_b}\|e_{t,s}\|_2^2 + \varepsilon},$$
     with $\varepsilon = 10^{-6}$ and input-conditioned inverse threshold
     $$\kappa_t = \mathrm{softplus}\!\left(w_{\kappa,l}^\top x_t + b_{\kappa,l}\right),$$
     initialized with $w_{\kappa,l} = 0$ and $b_{\kappa,l} = \ln(e^{0.5} - 1) \approx -0.4328$
     so $\kappa_0 = 0.5$ (effective Huber inflection $\delta_0 = 1/\kappa_0 = 2.0$,
     near the expected unit-scale RMS of pre-norm `v_t`). Smooth
     Pseudo-Huber matches piecewise Huber quadratically near $0$ and
     asymptotes to bounded norm $1/\kappa_t$ for large outliers while
     keeping $\partial \tilde{e}_t / \partial \kappa_t \neq 0$ everywhere.

5. **Linear chunk-parallel decayed scan & readout:**
   $$M_t = \lambda_t \odot M_{t-1} + g_{w,t}\,(k_{t-1} \otimes \tilde{e}_t),
   \qquad
   r_t = \bar{k}_t \otimes M_t,
   \qquad
   o_t = \gamma_l\,W_o\,\mathrm{LN}(r_t).$$
   Inside each chunk, $\tilde{e}_t$ depends only on $M_{t'-1}$, so the
   chunk recurrence is linear and associative; globally, a $T$-step causal
   pass updates $M_{t'-1}$ across chunk boundaries via the exact linear
   associative composition $\mathcal{C}_c = (\Lambda_c, B_c)$ (where
   $\Lambda_c = \prod_{t \in c} \lambda_t$ and $B_c$ is the chunk-end
   decayed impulse accumulation from zero initial chunk state), then
   computes within-chunk states in parallel (`O(b)` depth per chunk or
   fused Metal kernel).

### 2.3 Exact parameter accounting (`d=512, L=2, hmem_nb=128`)

| Module (per layer) | Shape | Params / layer | 2L total delta | Optimizer group (`muon.py`) |
|---|---|---|---|---|
| `hmem_pred` | `Linear(512, 512, bias=False)` | `262,144` (`260,096` live off-diag) | `+524,288` (`+520,192` live) | Muon (`ndim == 2`) |
| `hmem_pred_norm` | `RMSNorm(512)` | `512` | `+1,024` | AdamW (`ndim == 1`) |
| `hmem_pred_alpha` | `Parameter(())` | `1` | `+2` | AdamW (`ndim == 0`) |
| `hmem_huber_gate` (`yaad_huber` only) | `Linear(512, 1)` | `513` | `+1,026` | AdamW (`'gate'` in name) |

- Total params (`dp2_d512_ann` base = `4,873,225`):
  - **`mc_yaad_l2`**: **`5,398,539`** (`+525,314`; `5,394,443` live excluding `4,096` masked diagonal entries).
  - **`mc_yaad_huber`**: **`5,399,565`** (`+526,340`; `5,395,469` live).
  - **Parameter-matched Hebbian capacity control (`mc_hebb_nb168`, `hmem_nb=168`, `+40` slots):**
    `+533,200` (`+266,600`/layer) → **`5,406,425`** total (slightly **more**
    parameters and `+31.25%` more recurrent state than `mc_yaad_*`).
- At MQAR scale (`d=256, L=2, hmem_nb=64`): `yaad_l2` adds `+131,586`,
  `yaad_huber` adds `+132,100`; the parameter-matched Hebbian capacity
  control **`mq_hebb84`** (`hmem_nb=84`, `+20` slots) adds `+133,480`.

### 2.4 `OperaDecoder` exactness

`OperaDecoder` (`opera_lm/incremental.py`) carries one extra `[n_b, 4]`
tensor per layer (`hmem_M_chunk`, `2 KB` at `n_b=128`), snapshotting
`self.hmem_M[l].clone()` whenever `self.t % hmem_chunk == 0` before
computing $u_t = \bar{k}_{t-1} \otimes M_{\text{chunk}}$, $\hat{v}_t$,
$e_t$, $\tilde{e}_t$, and updating `self.hmem_M[l]`. Stateful single-token
decoding matches `forward()` to ≤ `1e-5`.

---

## 3. Arm 2 — OPERA-CMS (dyadic Fenwick-clocked holographic memory)

### 3.1 Flags (default = incumbent; flag-off is bitwise incumbent)

- `hmem_cms`: `None` (default, incumbent flat clock-0) or tuple of
  `(level, slots)` pairs summing to `hmem_nb`; single registered dose:
  **`hmem_cms=((0, 64), (3, 32), (6, 32))`** (summing to `128` at `d=512`;
  at `d=256, hmem_nb=64` informational MQAR check, scaled proportionally to
  `((0, 32), (3, 16), (6, 16))`).

### 3.2 Exact multi-clock architecture (Nested Learning Eq. 74 inside the Fenwick tree)

Partition the `n_b = 128` existing quaternion slots into three contiguous
slot slices $\mathcal{S}_0 = [0, 64)$, $\mathcal{S}_1 = [64, 96)$,
$\mathcal{S}_2 = [96, 128)$ assigned to Fenwick levels
$(\ell_0, \ell_1, \ell_2) = (0, 3, 6)$ with dyadic update periods
$C_m = 2^{\ell_m} \in \{1, 8, 64\}$ bytes:

1. **Bank 0 ($\ell_0 = 0$, $C_0 = 1$, $n_0 = 64$ slots):** Incumbent
   byte-level gated holographic memory writing from `current` on slots
   $\mathcal{S}_0$ with unit-normalized keys $k^{(0)}_t = \mathrm{norm}(W_k[:, \mathcal{S}_0]\,\text{current}_t)$
   and `hmem_write_gate_0`.
2. **Coarse Banks $m \in \{1, 2\}$ ($\ell_m \in \{3, 6\}$, $C_m \in \{8, 64\}$, $n_m = 32$ slots):**
   - **Write source:** Completed Fenwick tree nodes
     $u_{m, j} = \text{levels}[\ell_m][:, j, :] \in \mathbb{R}^{B \times d}$
     for chunk index $j \in \{0, \dots, N_m - 1\}$ where $N_m = \lfloor T / C_m \rfloor$.
     (Note: at $\ell_m = 0$, $u_{0,t}$ would be leaves `levels[0]`; Bank 0
     keeps incumbent `current` as its source.)
   - **Bank projections (slice-disjoint views of `hmem_k`, `hmem_v`, `hmem_forget_gate`, plus per-bank scalar write gate `hmem_cms_wgate[l][m]`):**
     $$k^{(m),W}_j = \mathrm{norm}\!\left(W_{k,m}\,u_{m,j}\right), \quad
     v^{(m)}_j = W_{v,m}\,u_{m,j},$$
     $$g^{(m)}_{w,j} = \sigma\!\left(w_{w,m}^\top u_{m,j} + b_{w,m}\right), \quad
     \lambda^{(m)}_j = \sigma\!\left(L^{(m)} + W_{f,m}\,u_{m,j}\right),$$
     with $b_{w,m} = 2.0$ and $W_{f,m} = 0$ at init (matching incumbent),
     and bank-local decay half-lives $L^{(m)}$ spaced log-uniformly in
     **bank ticks** (Bank 0: `8..512` bytes; Bank 1: `4..256` ticks =
     `32..2048` bytes; Bank 2: `2..128` ticks = `128..8192` bytes).
   - **Coarse-clock decayed scan (length $N_m = \lfloor T / C_m \rfloor$):**
     $$\widetilde{M}^{(m)}_j = \lambda^{(m)}_j \odot \widetilde{M}^{(m)}_{j-1}
     + g^{(m)}_{w,j}\,\big(k^{(m),W}_{j-1} \otimes v^{(m)}_j\big),
     \qquad \widetilde{M}^{(m)}_{-1} = 0,\; k^{(m),W}_{-1} = 0.$$
   - **Strict causal broadcast to every byte position $t \in \{0, \dots, T-1\}$:**
     Fenwick node $u_{m, j}$ spans bytes $[j\,C_m,\; (j+1)\,C_m - 1]$
     and is therefore strictly non-causal before byte $t = (j+1)C_m - 1$.
     Accordingly, byte $t$ may read ONLY up to completed chunk
     $j_{\max}(t) = \lfloor (t + 1) / C_m \rfloor - 1$:
     $$M^{(m)}_t = \begin{cases}
     0, & t < C_m - 1 \text{ (or } \ell_m \ge \text{len}(\text{levels})\text{)}, \\
     \widetilde{M}^{(m)}_{\lfloor (t + 1) / C_m \rfloor - 1}, & t \ge C_m - 1.
     \end{cases}$$

     **Boundary verification table ($C_m = 8$, $\ell_m = 3$):**

     | Byte index $t$ | $t + 1$ | $\lfloor (t+1)/8 \rfloor - 1$ | Broadcast bank state $M^{(1)}_t$ | Span dependency | Causal? |
     |---|---|---|---|---|---|
     | $0 \dots 6$ | $1 \dots 7$ | $-1$ | $0$ | none | Yes |
     | $7$ | $8$ | $0$ | $\widetilde{M}^{(1)}_0$ | $u_{1,0}$ covers $[0, 7]$ | Yes (self included) |
     | $14$ | $15$ | $0$ | $\widetilde{M}^{(1)}_0$ | $[0, 7]$ (wait for $t=15$) | Yes |
     | $15$ | $16$ | $1$ | $\widetilde{M}^{(1)}_1$ | $u_{1,0}, u_{1,1}$ cover $[0, 15]$ | Yes |

   - **Continuous per-byte readout query:**
     Every byte queries Bank 0 from `current_t` (incumbent) and coarse
     Banks $m \in \{1, 2\}$ from the **pre-memory Fenwick fold state**
     `prefix_t` (`model.py:3518`, which summarizes the current partial prefix
     $[0, t]$ in the Fenwick node representation space), **sharing** the
     bank key weights $W_{k,m}$ with zero extra query weights:
     $$q^{(m)}_t = \mathrm{norm}\!\left(W_{k,m}\,\text{prefix}_t\right),
     \qquad
     r^{(m)}_t = \bar{q}^{(m)}_t \otimes M^{(m)}_t.$$
     (At $t < C_m - 1$, $M^{(m)}_t = 0 \implies r^{(m)}_t = 0$, strictly
     causal.)
   - **Per-bank LayerNorm & readout:**
     Apply independent `LayerNorm(4 * n_m)` **per bank** before
     concatenating $[r^{(0)}_t, r^{(1)}_t, r^{(2)}_t]$ along the feature
     dimension and projecting via shared `hmem_o` and `hmem_gain`
     (init `0.0`). Per-bank `LayerNorm` has the exact same parameter count
     as shared `LayerNorm(512)` (`1,024` weights+biases/layer) while
     preventing zeroed early banks ($t < 63$) from distorting Bank 0's
     normalization variance.

### 3.3 Exact parameter & scan-compute budget (`d=512, L=2, hmem_nb=128`)

| Quantity | Incumbent (`dp2_d512_ann`) | `mc_cms_036` | Delta |
|---|---|---|---|
| Slots / recurrent state per layer | `128` (`512` floats) | `64 + 32 + 32 = 128` (`512` floats) | **`0`** (`0%`) |
| Key / Value / Output / Forget / Norm / Gain params | `1,706,242` (2L) | `1,706,242` (2L, sliced across banks) | **`0`** |
| Extra write gates (`Linear(512, 1)` for Banks 1 & 2) | `0` | `2 × 513` / layer = `2,052` (2L) | **`+2,052`** (`+0.042%`) |
| **Total model params** | **`4,873,225`** | **`4,875,277`** | **`+2,052`** |
| Recurrence scan slot-steps per $T$ tokens | `128 · T` | `(64 + 32/8 + 32/64) · T = 68.5 · T` | **`−46.5%` scan work** |

Note on `grad_checkpoint == 'layer'` (`model.py:3536`): `OperaSpinorFenwickTree.forward` computes `levels` and `prefix` inside `_layer_body(current, layer_idx, T)` right before `_hmem_read`, so `_hmem_read_cms(current, prefix, levels, layer_idx)` stays completely compatible with layer gradient checkpointing.

### 3.4 `OperaDecoder` exactness

`OperaDecoder.append` (`opera_lm/incremental.py:241-266`) already builds
every Fenwick tree node `(k, j)` on the **exact byte** `t` at which its
dyadic span completes (`t = (j+1) * 2^k - 1`). Maintaining one bank
state `(hmem_cms_M[l][m], hmem_cms_kprev[l][m])` of shape `[n_m, 4]` per
bank:
- Whenever the tree loop builds a node at level `k == ℓ_m`, step Bank
  `m` once using that newly completed node `ins`.
- After `prefix` is assembled (`incremental.py:296`), query Bank 0 from
  `x` and Banks $m \in \{1, 2\}$ from `prefix`, normalize per bank,
  concatenate, and project through `hmem_o`.
Total decoder memory state stays identical (`128` quaternion slots +
`128` `kprev` slots/layer); `append()` matches `forward()` to ≤ `1e-5`.

---

## 4. Invariants, protocol, arms & runtime guard

### 4.1 Invariants check

- **I1 (Position & scale symmetry):** Strictly NO positional embeddings
  or positional coordinates injected. Honest disclosure: Yaad introduces
  a fixed chunk boundary phase `t mod 16` via chunk-start state unbinding
  (same class as sliding/chunked Linear RNN kernels in MIRAS §5.4), and
  CMS ties slower memory banks to the Fenwick tree's existing dyadic
  grid `t mod 2^ℓ` (no learned position parameters).
- **I2 (Attention-free / $\mathcal{O}(d)$ state invariant):** Strictly NO
  softmax over positions, NO attention score matrices, and NO $d\times d$
  KV outer-product state. Every memory slot remains a 4-component
  quaternion ($\mathcal{O}(d)$ total state per layer: `512` floats). In
  Yaad, $W_{\text{pred},l}^{\text{hollow}}$ mixes across already-unbound
  key-aligned slot values *within a fixed-dimension projection*, never
  forming a token-to-token or $d \times d$ outer-product state tensor.
- **I3 (Compose node untouched):** Tree composition `_compose` and `rot_free`
  are completely untouched across all arms.
- **I4 (Exact causality & incremental equivalence):** Byte $t$ depends
  exclusively on inputs $\le t$ in both `forward()` and `OperaDecoder`.

### 4.2 Stage 0 — Fast MQAR pre-screen (`experiments/mqar.py`, Yaad early filter)

Run first (`~5–10` min/run on MPS) before paying multi-hour LM budgets:
- Config: `d=256`, `layers=2`, `steps=4000`, `batch=64`, `hmem_nb=64`,
  `hmem_decay='gated'`, `resid='add'`, `T=256`, `pairs=[4, 8, 16, 32]`,
  plus an `N=64` stress test at `T=384` (`2N = 128` binding tokens +
  `64` queries fit within `384`). **2 seeds (`0, 1`) per arm.**
- Stage-0 arms:
  - `mq_hebb64`: `hmem_rule='hebbian'`, `hmem_nb=64` (incumbent baseline,
    expected `~0.789 / 0.399` at `N=16/32`)
  - `mq_hebb84`: `hmem_rule='hebbian'`, `hmem_nb=84` (parameter-matched
    Hebbian control at `d=256`)
  - `mq_yaad_l2`: `hmem_rule='yaad_l2'`, `hmem_nb=64`, `hmem_chunk=16`
  - `mq_yaad_huber`: `hmem_rule='yaad_huber'`, `hmem_nb=64`, `hmem_chunk=16`
- *Informative non-gating check for CMS:* Run `mq_cms_036` (`hmem_cms=((0, 32), (3, 16), (6, 16))`)
  on the same MQAR suite purely to document the expected token-level
  half-slot effect (`32` byte-level slots vs `64`), NOT as a gate on CMS.

### 4.3 Stage 1 — Language modeling & recall battery (`experiments/repr_study.py`)

Protocol identical to `dp2_d512_ann`: Simple English Wikipedia bytes,
`T=1024`, `d=512`, `nb=128`, `L=2`, `3,000` steps, `batch=8`,
`head_mode='stream'`, `resid_mode='add'`, `resid_init_scale='auto'`,
`aux_anneal_frac=0.5`, `fold_impl='downsweep'`, `use_metal=True`,
`hmem_nb=128`, `hmem_decay='gated'`, `node_product='quat'`, Muon
`lr=0.02` / `muon_include='fusion_gate'` / `muon_wd=0.01`, **3 paired
seeds (`42, 43, 44`) per arm**, serialized on Apple Silicon MPS.

| Arm name | Config delta vs `dp2_d512_ann` | Total params | Purpose |
|---|---|---|---|
| `mc_off` | None (fresh same-session incumbent) | `4,873,225` | 3-seed control (`1.8356 ± 0.0059` historical check) |
| `mc_hebb_nb168` | `hmem_nb=168` (`+40` slots) | `5,406,425` | Param-matched Hebbian capacity control for Yaad |
| `mc_yaad_l2` | `hmem_rule='yaad_l2'`, `hmem_chunk=16` | `5,398,539` | MIRAS cross-slot residual without Huber clipping |
| `mc_yaad_huber` | `hmem_rule='yaad_huber'`, `hmem_chunk=16` | `5,399,565` | Full OPERA-Yaad (cross-slot residual + Pseudo-Huber) |
| `mc_cms_036` | `hmem_cms=((0, 64), (3, 32), (6, 32))` | `4,875,277` | OPERA-CMS (dyadic Fenwick-clocked memory) |

(`mc_yaad_l2` and `mc_yaad_huber` run Stage 1 ONLY if Stage 0 clears the
**Y-MQAR** kill-switch in §5.1.)

**Required post-training evaluations (every Stage-1 arm, all 3 seeds or
canonical seed 42 where noted):**
1. **`experiments/eval_position.py --eval-len 4096 --train-len 1024`** —
   per-position BPB bands (`0–512`, `512–1024`, `1025–2048`, `2049–4096`).
2. **`experiments/mi_curve.py --lmax 2048 --n-seqs 64`** — captured MI
   curve $I(\ell)$ over $\ell \in [1, 2048]$, log-log slope over `[16, 1024]`,
   and `1024 → 2048` plateau growth.
3. **Mechanism diagnostics (no extra training runs):**
   - For Yaad: held-out chunk-interior ($t \ge b$) innovation ratio
     $\mathbb{E}[\|e_t\|_{\text{RMS}} / \|v_t\|_{\text{RMS}}]$, active
     Pseudo-Huber clip fraction $\Pr(\|e_t\|_{\text{RMS}} > 1/\kappa_t)$,
     effective write energy ratio $\mathbb{E}[\|\tilde{e}_t\|_{\text{RMS}} / \|v_t\|_{\text{RMS}}]$,
     and held-out BPB with `alpha_l` forced to `0.0` at eval.
   - For CMS: held-out BPB & position-band ablation with slow banks
     ($m \in \{1, 2\}$) zeroed at eval (`r^{(1)}_t = r^{(2)}_t = 0`), plus
     per-level compose-weight gradient share via `enable_level_capture()`
     (`opera_lm/model.py:346`).

### 4.4 Stage 2 — Conditional composition & confirmatory `noprod` check (gated)

- **Composition (`mc_yaad_cms`):** Unlocked ONLY if at least one Stage-1
  mechanism passes its adoption + kill-switch gates in §5 (or if both
  pass). Applies the winning Yaad rule per bank inside `cms_036` (hollow
  per-bank `64×4`, `32×4`, `32×4` denoisers = `+196,608` projection params
  across 2 layers — `~2.6×` fewer extra weights than flat Yaad; Bank 2 runs
  exact online $b=1$ since $T/64 = 16$ ticks, Bank 1 runs chunk size
  `min(16, T//8)`). Evaluated on the same 3-seed Stage-1 protocol against
  Stage-1 winners (`+3` seeds only if unlocked).
- **`node_product='none'` check:** Reserved strictly as a post-adoption
  confirmatory check on any arm that has ALREADY passed §5 against
  `mc_off`, confirming the gain stacks cleanly on the best node variant
  (`1.8153 ± 0.0027` baseline).

### 4.5 Runtime & cost guard

Before launching 3-seed Stage-1 runs, run a **100-step wall-clock
benchmark** on MPS for each new arm against `mc_off` (`~15–30` min / 3k
steps):
- **Wall-clock ceiling:** If eager `mc_yaad_*` exceeds **`3.0×` `mc_off`
  step time** (`> ~60–90` min / 3k steps), stop and implement a fused
  Metal forward/backward chunk-scan kernel (matching the PyTorch
  reference to `≤ 1e-5` in `selftest`) BEFORE launching the 3k-step runs.
  Adding a numerically identical Metal kernel is pre-approved as an
  engineering optimization, NOT a protocol amendment.
- `mc_cms_036` scans only `68.5·T` slot-steps vs `128·T` and is expected
  to run `≤ 1.15×` `mc_off` step time.

---

## 5. Gates (registered)

- **Y-MQAR (Stage 0 Yaad screen & early kill-switch, 2-seed mean on
  `d=256, 64 slots`):**
  - *Pass to Stage 1:* At `N=32`, `mq_yaad_l2` or `mq_yaad_huber` must beat
    `mq_hebb64` (`~0.399`) by **≥ `+0.100`** accuracy with flat recall
    across distance buckets (`max - min ≤ 0.08`), AND either beat
    `mq_hebb84` or land within `0.020` of `mq_hebb84` (using `24%`
    smaller recurrent state), plus improve on `N=64` (`T=384`).
  - *Hard kill-switch:* If **NEITHER** `mq_yaad_l2` **NOR** `mq_yaad_huber`
    beats `mq_hebb64` by **≥ `+0.050`** at `N=32`, **HALT Yaad before
    Stage-1 LM training** and close Arm 1 as an early MQAR null.

- **Y-H1 (Yaad LM adopt):**
  An active Yaad arm (`mc_yaad_l2` or `mc_yaad_huber`) adopts ONLY if all
  four hold vs `mc_off` and `mc_hebb_nb168`:
  1. 3-seed mean BPB ≤ `mc_off` − **`0.018`** (~`1.0%` improvement;
     `> 3×` incumbent 3-seed std of `0.0059` BPB);
  2. Wins paired head-to-head on **all 3 seeds** (`42, 43, 44`);
  3. 3-seed mean BPB strictly beats `mc_hebb_nb168` (`5.406M` capacity
     control);
  4. Extrapolation BPB at `1025–2048` and `2049–4096` (`eval_position.py`)
     is not worse than `mc_off` by `> 0.5%`.

- **Y-H2 (Yaad mechanism kill-switch — binding):**
  The adopting Yaad arm must show on held-out sequences ($t \ge 16$):
  1. Mean cross-slot innovation ratio $\mathbb{E}[\|e_t\|_{\text{RMS}} / \|v_t\|_{\text{RMS}}] \le \mathbf{0.85}$
     (confirming the hollow denoiser actually removes predictable content);
  2. Forcing `alpha_l = 0` at eval degrades held-out BPB by **≥ `+0.005`**;
  3. For **`mc_yaad_huber`** specifically: active Pseudo-Huber clipping
     ($\|e_t\|_{\text{RMS}} > 1/\kappa_t$) occurs on **`5%–50%`** of
     tokens (neither inert `<5%` nor saturated `>50%`). To prefer
     `mc_yaad_huber` over `mc_yaad_l2`, it must beat `mc_yaad_l2` on at
     least `2/3` seeds OR match within `0.003` BPB while strictly beating
     `mc_yaad_l2` on `2049–4096` extrapolation BPB.

- **C-H1 (CMS LM adopt):**
  `mc_cms_036` adopts ONLY if all four hold vs `mc_off`:
  1. 3-seed mean BPB ≤ `mc_off` − **`0.018`** (~`1.0%`; `> 3×` std);
  2. Wins paired head-to-head on **all 3 seeds** (`42, 43, 44`);
  3. Strictly improves BOTH `512–1024` and `1025–2048` position-band BPB
     (`eval_position.py`) AND strictly lifts the `1024–2048` MI plateau
     (`mi_curve.py`);
  4. Extrapolation BPB at `2049–4096` is not worse than `mc_off` (`≤ 0.0%`
     regression).

- **C-H2 (CMS mechanism kill-switch — binding):**
  Zeroing slow banks $m \in \{1, 2\}$ (`ℓ=3, 6`) at evaluation must:
  1. Degrade held-out BPB by **≥ `+0.020`**;
  2. Hurt `1025–2048` BPB strictly more than `0–64` BPB (confirming the
     gain is long-range multi-clock recall rather than an extra local bias);
  3. Increase the fraction of compose-weight gradient norm carried by
     tree levels $\ell \ge 3$ relative to `mc_off` (measured via
     `enable_level_capture()`).

- **Guards (all arms, mandatory before any training run):**
  - `python -m opera_lm.selftest` **ALL PASS**, extended with unit tests
    for:
    1. Flags-off bitwise equivalence (`hmem_rule='hebbian', hmem_cms=None`);
    2. `yaad_l2` init equivalence (`alpha_l=0` matches incumbent forward &
       grads to float noise `≤ 1e-6`);
    3. Exact hollow mask guard (`diag_4x4(W_pred_hollow) == 0` including
       after a `Muon` optimizer step with weight decay);
    4. Strict future-perturbation causality tests (mutating tokens $> t$
       leaves logits $\le t$ unchanged to `0.0` for both Yaad and CMS,
       specifically testing Bank-1/2 chunk boundaries $t = 6, 7, 14, 15, 62, 63$);
    5. `OperaDecoder.append()` vs `forward()` exactness (`max |diff| ≤ 1e-5`)
       at non-power-of-2 sequence length `T = 150`;
    6. Short-sequence guard for CMS (`T = 32 < 64`, verifying Bank 2 safely
       emits zeros without shape/index errors);
    7. `grad_checkpoint='layer'` forward/grad parity for both arms.
  - Exact parameter counts logged and verified against §2.3 / §3.3; single
    registered dose per arm.

---

## 6. Pre-stated interpretations (binding)

### 6.1 OPERA-Yaad decision matrix

| Outcome | Interpretation & action |
|---|---|
| **Y-MQAR fail (`< +0.05` at `N=32`)** | Cross-slot residual write does not cure slot interference; **halt Yaad before Stage 1**. Close as early MQAR null; report why hollow cross-slot prediction was insufficient. |
| **Y-H1 PASS + `mc_yaad_l2` beats `mc_hebb_nb168` + Y-H2 PASS** | **Adopt OPERA-Yaad.** Cross-slot residual prediction breaks §3.4's single-slot collapse; adopt `yaad_huber` if Huber criterion in Y-H2 passes, else adopt `yaad_l2` (simpler, fewer parts). Unlock Stage 2. |
| **Y-H1 PASS vs `mc_off`, FAIL vs `mc_hebb_nb168`** | Gain is just the `+525k` capacity/state budget; **do NOT adopt** `hmem_pred` as a structural rule (capacity illusion, analogous to `st_wide` in `OPERA_Stream_prereg.md`). |
| **Y-H1 PASS + Y-H2 FAIL** | Loss moved without the denoiser or Huber clipping engaging (e.g. `alpha_l ≈ 0` acting as regularization); **no adoption**, close as noise/capacity side effect. |
| **Y-H1 FAIL + Y-H2 PASS (`N=32` MQAR gained & innovation shrank, no LM BPB gain)** | Redundancy filtering works on synthetic isolated pairs but does not improve byte-level language modeling at 4.9M/3k steps; **no LM adoption**, record dissociation honestly. |

### 6.2 OPERA-CMS decision matrix

| Outcome | Interpretation & action |
|---|---|
| **C-H1 PASS + C-H2 PASS** | **Adopt OPERA-CMS.** Multi-clock dyadic holographic banks raise long-span SNR and activate deep Fenwick levels (`ℓ ≥ 3`) at `+0.04%` parameters and `-46.5%` scan work. Unlock Stage 2. |
| **C-H1 PASS + C-H2 FAIL** | **No adoption** (slow banks idle; gain came merely from splitting Bank 0 / Bank normalization topology). |
| **C-H1 FAIL + C-H2 PASS** (slow banks carry real recall & deep levels wake up, but overall BPB misses `-0.018` because Bank 0 dropped from `128 → 64` byte slots) | Fast byte-rate capacity (`64` vs `128` slots) is too tight at `nb=128`; **do NOT adopt at `(64, 32, 32)` and do NOT sweep weights now**. Any retry with wider byte bank (e.g. `(96, 16, 16)`) requires a separate registered amendment. |
| **C-H1 FAIL + C-H2 FAIL** | Closed; coarse Fenwick nodes (`levels[3], levels[6]`) do not form effective associative keys/values at this scale. |

---

## 7. Relationship to the in-house record (prior results, disclosed)

- **Single-slot delta-rule collapse (`docs/OPERA_Paper_Draft_v2.3.md` §3.4):**
  Proved within-slot $M - k \otimes (\bar{k} \otimes M) = 0$. `yaad_l2` /
  `yaad_huber` avoids this theorem *only* by enforcing a zero-diagonal
  (hollow) cross-slot predictor `W_pred_hollow`.
- **Short causal conv `hmem_conv=4` null (Draft §3.5):** Falsified as
  redundant with the tree's local keys. Both arms here address *write-time
  redundancy / multi-timescale retention*, not short-window key smoothing.
- **Scale-graded fold readout `fold_grade` (`OPERA_ScaleGraded_prereg.md`):**
  Partitioned the *tree fold* slots by level without cross-byte memory.
  `OPERA-CMS` partitions the *holographic memory* slots by Fenwick level,
  using tree nodes as associative keys/values over long contexts.
- **Slow EMA context trace `dp2_d512_ann_ctx` (`ctx_trace=(32, 128, 512)`):**
  Unkeyed running averages of the stream (`O(d)` mean). `OPERA-CMS`
  maintains keyed associative bindings $(k_{j-1} \otimes v_j)$ on coarse
  Fenwick clocks, enabling content-addressed retrieval rather than blur.
- **Level-gradient balancing & LO-Muon (`docs/OPEN_scale_tied_operator.md`):**
  Both optimizer/gradient-reweighting attempts to wake deep tree levels
  were falsified (levels had near-orthogonal whitened gradients, median
  cosine `0.012`). `OPERA-CMS` gives deep levels an architectural recall
  target rather than reweighting existing scalar fold gradients.
- **`node_product` ablation (`Draft v2.3`, `repr_summary.json`):**
  Recorded `dp2_d512_ann` (`quat`, `1.8356`) vs `noprod` (`1.8153`).
  Neither Yaad nor CMS alters `_compose`, and primary testing locks
  `dp2_d512_ann` cleanly.

---

## 8. Honest risks

- **Intra-chunk staleness (`b = 16`):** Repeated identical bytes/keys
  within the same 16-byte chunk will all read the same chunk-start
  $M_{t'-1}$ and thus emit identical residuals $\tilde{e}_t$, potentially
  over-writing local byte repeats (`hhhh...`). Smaller chunks (`b=4`)
  would halve throughput on MPS; `b=16` is the single pre-registered
  tradeoff (`T/16 = 64` chunks at `T=1024`).
- **Hollow denoiser instability under recurrent reuse:** If `W_pred_hollow`
  over-amplifies slot predictions, $\hat{v}_t$ can overshoot $v_t$ and
  inject oscillatory errors; $\alpha_l = 0$ init, pre-projection `RMSNorm`,
  and `yaad_huber` clipping mitigate this, and Stage 0 (`Y-MQAR`) checks
  stability before LM training.
- **Fixed dyadic grid phase (CMS):** Word/phrase boundaries in English
  UTF-8 bytes do not align with $8$- or $64$-byte dyadic multiples
  (`t = 7, 15, ...`). Wait-until-span-completion induces sawtooth latency
  (up to `7` or `63` bytes before the newest coarse span commits to
  Bank 1/2), shifting burden onto Bank 0 (`64` byte slots). If `64`
  byte slots are insufficient, C-H1 FAIL + C-H2 PASS detects it cleanly.
- **Expected token-level MQAR trade-off on CMS:** Standard `experiments/mqar.py`
  places random single-token pairs at adjacent positions `(2i, 2i+1)`.
  Coarse 8- and 64-byte spans are poorly matched to single-token pair
  isolation, while Bank 0 loses half its byte slots (`64 → 32` at
  `d=256`), which is why CMS is gated on long-context byte LM (`C-H1/C-H2`),
  not `mqar.py`.
- **Wall-clock overhead of eager chunked scan (Yaad):** Unfused PyTorch
  chunk indexing on MPS can exceed `3×` incumbent step time; §4.5's
  `100`-step benchmark catches this before wasting compute.
- **Depth scope (`L=2`):** Stage 1 runs at `L=2`; interaction with deeper
  stacks (`L=4` `dp4_d364_ann` / `dp4_d512_ann`) is deferred to a follow-up
  amendment only if Stage 1 passes.

---

## Amendments log

*(empty — registered 2026-12-04; closed 2026-12-05 with recorded results in §9)*

---

## 9. Recorded results & binding verdicts (2026-12-05)

### 9.1 §4.5 100-step MPS wall-clock benchmark (`d=512, L=2, B=8, T=1024`)

Measured on Apple Silicon MPS (`bfloat16` autocast + Muon step, 10 warmup + 100 timed steps):

| Arm | Params | ms / step | Est. 3k steps | Ratio vs `mc_off` | §4.5 guard (`≤ 3.0×`) |
|---|---|---|---|---|---|
| `mc_off` | `4,873,225` | `257.9` | `12.9 min` | `1.00×` | baseline |
| `mc_cms_036` | `4,875,277` | `309.6` | `15.5 min` | `1.20×` | PASS |
| `mc_yaad_l2` | `5,398,539` | `836.9` | `41.8 min` | `3.24×` | TRIGGERED (`> 3.0×`) |
| `mc_yaad_huber` | `5,399,565` | `838.7` | `41.9 min` | `3.25×` | TRIGGERED (`> 3.0×`) |

### 9.2 Stage 0 `Y-MQAR` results (`runs_reprs/stage0_ymqar_summary.json`)

2-seed means (`seeds 0, 1`; `d=256, L=2, T=256, 4,000 steps`, `resid='add'`, `hmem_decay='gated'`):

| Arm | Slots | N=4 | N=8 | N=16 | N=32 | N=32 spread | N=64 @ T=384 |
|---|---|---|---|---|---|---|---|
| `mq_hebb64` *(control)* | `64` | `1.000` | `0.999` | `0.898` | **`0.533`** (`0.529 / 0.537`) | `0.151` | `0.232` |
| `mq_hebb84` *(param control)* | `84` | `1.000` | `1.000` | `0.960` | **`0.686`** (`0.682 / 0.691`) | `0.152` | **`0.303`** |
| `mq_yaad_l2` | `64` | `1.000` | `0.999` | `0.941` | **`0.590`** (`+0.057` vs 64, `−0.096` vs 84) | `0.181` | `0.235` |
| `mq_yaad_huber` | `64` | `1.000` | `0.999` | `0.940` | **`0.589`** (`+0.057` vs 64, `−0.097` vs 84) | `0.140` | `0.229` |
| `mq_cms_036` *(info only, 1 seed)* | `32+16+16` | `0.999` | `0.941` | `0.603` | `0.249` | `0.118` | `0.098` |

- Checkpoint inspection: `hmem_pred_alpha` moved cleanly (`~±0.65–0.74` layer 0, `~±0.25` layer 1), confirming cross-slot residual prediction escaped §3.4's single-slot collapse; `softplus(hmem_huber_gate.bias)` moved to `[0.580, 0.476]` (`s0`) / `[0.600, 0.461]` (`s1`).
- **Binding Stage-0 verdict:** Cleared the `+0.050` kill-switch (`+0.057` over `mq_hebb64`), **missed the `+0.100` clean pass**, and lost to parameter-matched `mq_hebb84` by `−0.096` (with `yaad_huber` adding `0.000` over `yaad_l2`). Raw holographic slots buy ~`3×` more recall per parameter than a `D × D` residual denoiser. Stage 1 `mc_yaad_*` LM runs were skipped and Yaad is closed cleanly.

### 9.3 Stage 1 `OPERA-CMS` results (`runs_reprs/stage1_cms_eval.json`)

**In-length BPB (`dp2_d512_ann`, SimpleWiki bytes, 3 paired seeds):**

| Seed | `mc_off` (`4,873,225`) | `mc_cms_036` (`4,875,277`) | Δ BPB |
|---|---|---|---|
| 42 | **`1.8436`** (`15.4 min`) | `1.8542` (`17.9 min`) | `+0.0106` |
| 43 | **`1.8296`** (`15.1 min`) | `1.8548` (`18.5 min`) | `+0.0252` |
| 44 | **`1.8340`** (`15.7 min`) | `1.8552` (`18.1 min`) | `+0.0212` |
| **3-seed mean** | **`1.8357`** | **`1.8547`** | **`+0.0190` (`C-H1 FAIL`)** |

**Captured MI curve (`experiments/mi_curve.py`, seed 42, 64 docs, `m=32`) & FineWeb `eval_position.py` (`4096` bytes):**
- `mc_off`: `I(1)=2.655`, `I(12)=8.813`, `I(1024)=15.089` → `I(2048)=14.311` (`−0.778` bits droop, `0.948×`).
- `mc_cms_036`: `I(1)=1.526`, `I(12)=7.657`, `I(1024)=15.199` → **`I(2048)=15.022`** (`−0.177` bits, **`0.988×`**, **`+0.711` bits higher at 2,048 bytes**).
- FineWeb 236-doc extrapolation ratios (`2049-4096 / 1-1024`): `mc_cms_036` `0.986× / 0.979× / 0.985×` vs `mc_off` `0.990× / 0.985× / 0.980×`.

**`C-H2` Mechanism kill-switch (`3/3` seeds PASS):**

| Diagnostic | Seed 42 | Seed 43 | Seed 44 | Gate |
|---|---|---|---|---|
| Zero slow banks overall ΔBPB (SimpleWiki / FineWeb) | `+0.0819` / `+0.0838` | `+0.0823` / `+0.0820` | `+0.0770` / `+0.0706` | `≥ +0.020` PASS |
| SimpleWiki `1025–2048` vs `0–64` ΔBPB | `+0.0885` vs `+0.0179` | `+0.0849` vs `+0.0171` | `+0.0812` vs `+0.0229` | `1025–2048 > 0–64` PASS |
| Compose grad² share `ℓ ≥ 3` (`mc_off → mc_cms`) | `0.0825 → 0.0929` | `0.0742 → 0.0856` | `0.0615 → 0.0700` | increase PASS |

- **Binding Stage-1 verdict (§6.2 Quadrant 3 — `C-H1 FAIL + C-H2 PASS`):** Slow Fenwick banks (`ℓ=3, 6`) genuinely carry long-range recall, flatten 2× MI droop, and wake deep tree gradients on 3/3 seeds, **but cannibalizing Bank 0 from `128 → 64` byte slots cost more in-length BPB (`+0.0190`) than the slow banks gained.** `mc_cms_036` is **NOT adopted** at `(64, 32, 32)`; follow-up non-cannibalizing CMS (`(128, 16, 16)`) + factored state expansion + `prefix`-keyed Layer-0 memory are drafted in `docs/OPERA_StateKey_prereg.md`.
