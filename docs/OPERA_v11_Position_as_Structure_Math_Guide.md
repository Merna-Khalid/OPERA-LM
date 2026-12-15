# OPERA-v11 (*Position as Structure*) — Architecture & Mathematics Study Guide

> **Purpose of this document:** A clean, self-contained reference for studying and explaining **OPERA-v11**, stripping away the 50+ exploratory ablation branches in `opera_lm/model.py` down to the exact mathematical equations, complexity bounds, intuition, and defense against every standard reviewer question.

---

## 1. High-Level Overview & What Makes OPERA-v11 Distinct

Standard Transformers inject position as coordinates (RoPE phases or sinusoidal/learned vectors) and compare every pair of past tokens via quadratic $O(T^2)$ attention. **OPERA-v11** has:
- **Zero self-attention** (no $QK^\top$ matrices, no KV cache, $O(1)$ per-token inference memory),
- **Zero positional encodings** (`pe_mode='none'`),
- **Zero tokenizer dependencies** ($V = 259$: `0 = pad`, `2 = EOS`, `3..258 = UTF-8 bytes 0..255`).

Instead, position emerges from **two complementary inductive biases**:
1. **Position as Structure (Fenwick Spinor Tree + Sheaf Coboundary Frame):** Every prefix length $t \in \{1, \dots, T\}$ is computed by a *unique* binary-indexed tree reduction circuit determined by the binary decomposition of $t$, feeding a causal sheaf coboundary residual that converts raw tree summaries into local prediction errors.
2. **Rank-$P$ Selective-Erase Associative Memory (`GDelta`, $P = 32$):** A fixed-size matrix fast weight $S_t \in \mathbb{R}^{H \times P \times P}$ performs online delta-rule regression over normalized keys, conditioned directly on the hierarchical Fenwick frame so Layer 0 already has multi-scale keys.

```mermaid
flowchart TD
    IN["Raw UTF-8 Bytes x_{1..T} (V=259)"] --> EMB["Word Embedding E(x) in R^{T x d}"]
    EMB --> STEM["Multi-Scale Gated Byte Stem (3-gram x 5-gram Causal DWConv)"]
    STEM --> D0["Stream h^{(0)} in R^{T x d}"]

    subgraph BLOCK["OPERA-v11 Layer l in {0..L-1}"]
        DS["DenseStream('convex'): convex mix of h^{(0..l)}"] --> SC["Causal Stream DWConv (K=4)"]
        SC --> LN1["Pre-Norm x = TreeInNorm(c)"]
        LN1 --> TREE["Fenwick Spinor Tree + Downsweep Prefix Readout -> p_t"]
        LN1 --> COB["Causal Sheaf Coboundary: W_cob (x_t - p_{t-1})"]
        TREE --> FOUT["PeriTreeNorm(W_mix p_t + W_cob(x_t - p_{t-1})) -> u_frame"]
        COB --> FOUT
        FOUT --> ADD1["x_frame = c + u_frame"]
        ADD1 --> LN2["FrameNorm -> u_mem"]
        LN2 --> GD["Rank-32 Gated DeltaNet (DWConv4, L2 keys, V0-lerp) -> PeriMixNorm -> u_mem_out"]
        ADD1 --> ADD2["x_post = x_frame + u_mem_out"]
        GD --> ADD2
        ADD2 --> FFN["FFN_Norm -> SwiGLU(d -> d) -> PeriFFNNorm"]
        ADD2 --> ADD3["h^{(l+1)} = x_post + u_ffn"]
        FFN --> ADD3
    end

    D0 --> DS
    ADD3 --> FINAL["StreamNorm -> Linear Head W_out -> Logits"]
```

---

## 2. Exact Tensor Dimensions (`opera_v11_arch_kwargs`)

Every layer uses canonical proportional sizing (`opera_lm/model.py:opera_v11_arch_kwargs`):

| Quantity | Formula | At `d=320, L=3` (`5.68M`) | At `d=1024, L=3` (`56.4M`) | At `d=1536, L=8` (`334M`) |
|---|---|---:|---:|---:|
| Spinor blocks $N_b$ | $d / 4$ | `80` (`80 × 4 = 320`) | `256` | `384` |
| Byte-stem inner dim $d_s$ | $\mathrm{round}_{16}(112 \cdot d / 320)$ | `112` | `352` | `544` |
| `GDelta` head count $H$ | $\mathrm{round}(37 \cdot d / 320)$ | `37` | `118` | `178` |
| `GDelta` head rank $P$ | fixed `32` (`1` CUDA warp) | `32` | `32` | `32` |
| Total memory width $D$ | $H \cdot P$ | `1,184` | `3,776` | `5,696` |
| Active state floats / layer | $H \cdot P^2$ | `37,888` | `120,832` | `182,272` |
| `V0-lerp` bottleneck $r_v$ | $\max(32, \lfloor d/10 \rfloor_8)$ | `32` | `96` | `152` |
| `SwiGLU` hidden / out | $d_{\text{ffn}} = d$ | `320` | `1024` | `1536` |

---

## 3. Component-by-Component Mathematics

### Stage 0 — Multi-Scale Causal Gated Byte-Ngram Stem (Bytes Only)
Raw byte embeddings obey a steep Zipf distribution over $259$ symbols, confining $h^{(0)}$ to an effective rank of $\approx 15/320$. Before Layer $0$, a bilinear causal depthwise stem (`byte_stem_dim`) lifts embeddings into local morphological $3$–$5$-gram features (related to BLT $n$-grams and Canon layers):
$$e = \mathrm{RMSNorm}(E(x_{1..T})) \in \mathbb{R}^{T \times d}, \qquad [u_{\text{raw}}, v_{\text{raw}}] = W_{\text{stem,in}} e \in \mathbb{R}^{T \times 2 d_s}$$
$$u_t = u_{\text{raw}, t} + \sum_{j=0}^{2} w^{(u)}_{:, j} \odot u_{\text{raw}, t-j}, \qquad v_t = v_{\text{raw}, t} + \sum_{j=0}^{4} w^{(v)}_{:, j} \odot v_{\text{raw}, t-j}$$
$$h^{(0)}_t = E(x_t) + \mathrm{PeriStemNorm}\!\Big(W_{\text{stem,out}}\big(\mathrm{SiLU}(u_t) \odot v_t\big)\Big)$$
**Intuition:** Because $\mathrm{SiLU}(u_t) \odot v_t$ is a multiplicative product across $3$-byte and $5$-byte windows, single characters cannot remain linearly trapped in a $259$-point Zipf subspace — post-stem participation ratio rises immediately (`15.2 → 18.9` in controlled probes), feeding richer keys into Layer 0.

---

### Step 1 of Layer $l$ — `DenseStream('convex')` & Causal Stream Conv
Rather than seeing only $h^{(l)}$, each layer $l \ge 1$ takes a learned **convex combination** of all prior layer outputs $\{h^{(0)}, \dots, h^{(l)}\}$ (`opera_lm/model.py`):
$$w^{(l)} = \mathrm{softmax}(\alpha^{(l)}) \in \Delta^{l+1}, \qquad c^{(l)} = \sum_{j=0}^{l} w^{(l)}_j h^{(j)}$$
initialized toward the latest stream ($\alpha^{(l)} = [0, \dots, 0, \ln(9(l+1))] \implies w^{(l)}_l = 0.9$). A causal $4$-tap depthwise residual convolution then refreshes local neighbor features before tree construction:
$$c^{(l)}_t \leftarrow c^{(l)}_t + \sum_{j=0}^{3} w^{\text{stream}}_{l,:,j} \odot c^{(l)}_{t-j}, \qquad x^{(l)} = \mathrm{TreeInNorm}_l(c^{(l)})$$

---

### Step 2 of Layer $l$ — Spinor Compose Node $\mathcal{C}_\theta$ & Fenwick Prefix Circuit ("Position as Structure")

#### 2.1 The Pairwise Compose Operator $\mathcal{C}_\theta$
Each token vector $h \in \mathbb{R}^d$ is partitioned into $N_b = d/4$ **4D blocks** spanning scalar + 3-vector coordinates $(s_k, \mathbf{v}_k) \in \mathbb{R} \oplus \mathbb{R}^3$ (the even subalgebra $\mathrm{Cl}^+(3)$). Given two adjacent child spans $h_L = (s_L, \mathbf{v}_L)$ and $h_R = (s_R, \mathbf{v}_R)$:
1. **Per-block $3\times 3$ frame transforms** (`rot_mode='free'` — unconstrained matrices trained with Muon, proven superior to constrained $\mathrm{SO}(3)$ matrices because Muon uses operator norm / frame scale to weight blocks):
   $$\tilde{\mathbf{v}}_L = R_L \mathbf{v}_L, \qquad \tilde{\mathbf{v}}_R = R_R \mathbf{v}_R, \qquad R_L, R_R, R_O \in \mathbb{R}^{N_b \times 3 \times 3}$$
2. **Data-dependent binary fusion gate** (`trim_fusion_gate=True`, `node_product='none'` — a 3-seed ablation showed dropping the bilinear Clifford product reduces interference and lowers BPB):
   $$[g_L, g_R] = \sigma\!\big(W_{\text{gate}}[h_L; h_R] + b_{\text{gate}}\big) \in (0, 1)^{N_b \times 2}$$
   $$\tilde{h}_{\text{raw}} = \Big(g_L \odot s_L + g_R \odot s_R,\;\; R_O\big(g_L \odot \tilde{\mathbf{v}}_L + g_R \odot \tilde{\mathbf{v}}_R\big)\Big)$$
3. **LayerNorm + overflow-safe non-saturating activation:**
   $$\mathcal{C}_\theta(h_L, h_R) = \phi\!\big(\mathrm{LayerNorm}(\tilde{h}_{\text{raw}})\big), \qquad \phi(z) = \tanh(z) + 0.1 z$$
   *(Computed in Triton using the overflow-safe identity $\tanh(z) = \mathrm{sign}(z)\frac{1 - e^{-2|z|}}{1 + e^{-2|z|}}$ so $\mathrm{LayerNorm}$ outputs $|z| \le \sqrt{d} > 44.4$ never overflow $\exp(2z)$ at wide $d$.)*

Because $\mathcal{C}_\theta$ is **non-associative** (gates depend nonlinearly on children, and $R_L \neq R_R$), re-bracketing $(A \circ B) \circ C$ vs $A \circ (B \circ C)$ produces strictly distinct states.

#### 2.2 Fenwick (Binary-Indexed) Prefix Decomposition
First, `build_tree` computes the dyadic bottom-up binary tree over $x^{(l)}_{0..T-1}$:
$$\mathrm{lv}_{0}[i] = x^{(l)}_i, \qquad \mathrm{lv}_{k}[j] = \mathcal{C}_\theta\!\big(\mathrm{lv}_{k-1}[2j],\; \mathrm{lv}_{k-1}[2j+1]\big) \quad \text{covering } [j 2^k, (j+1)2^k)$$
For any prefix $0..t$ of length $t+1$, decompose $t+1$ into powers of two (its binary bits, MSB to LSB):
$$t + 1 = \sum_{r=0}^{s(t)-1} 2^{k_r}, \qquad k_0 > k_1 > \dots > k_{s(t)-1} \ge 0$$
This uniquely partitions $[0, t+1)$ into $s(t) \le \lfloor \log_2(t+1) \rfloor + 1$ disjoint dyadic spans $B_{r}$ (`fenwick_blocks`), which are reduced **largest-span first (`fold_mode='left'`)**:
$$p^{(l)}_t = \mathcal{C}_\theta\!\Big(\dots \mathcal{C}_\theta\big(\mathcal{C}_\theta(B_0, B_1), B_2\big) \dots , B_{s(t)-1}\Big)$$

**Why "Position is Structure":**
- Prefix length `7` (`0b111`) composes spans `4 + 2 + 1`: $\mathcal{C}_\theta(\mathcal{C}_\theta(B_4, B_2), B_1)$.
- Prefix length `8` (`0b1000`) reads one single root node $B_8$ directly!
- Two distinct positions $t \neq t'$ **never share the same computation tree shape or gate depth**. Even without positional embeddings, the model always knows its absolute structural scale and offset directly from the circuit topology!

#### 2.3 $O(T)$ Prefix Work via `downsweep`
Wait — naively reducing $s(t) = \mathrm{popcount}(t+1)$ blocks independently per $t$ takes $\sim \frac{T}{2}\log_2 T$ compose calls. With `fold_impl='downsweep'`:
- Every intermediate prefix accumulator ending at a dyadic node boundary is **computed once top-down** and shared across all descendants (`4,097` compose calls total at $T=1024$ instead of `9,216` — exact $2.25\times$ reduction with identical output math).

---

### Step 3 of Layer $l$ — Causal Sheaf Coboundary & Sequential Coupling (`sheaf_seq`)

In early OPERA (`v8`/`v9`), the Fenwick tree and associative memory ran *in parallel*, starving Layer 0 keys and wasting tree features. In **OPERA-v10/v11** (`block_mode='sheaf_seq'`), the tree first builds a **predictive multi-scale coordinate frame**:
$$p^{(l)}_{-1} = 0, \qquad u_{\text{frame}, t}^{(l)} = \mathrm{PeriTreeNorm}_l\!\Big(W_{\text{mix}}^{(l)} p^{(l)}_t + W_{\text{cob}}^{(l)}\big(x^{(l)}_t - p^{(l)}_{t-1}\big)\Big)$$
$$x_{\text{frame}}^{(l)} = c^{(l)} + u_{\text{frame}}^{(l)}, \qquad u_{\text{mem}}^{(l)} = \mathrm{FrameNorm}_l(x_{\text{frame}}^{(l)})$$

**Mathematical interpretation (Hilbert-Bundle & Cellular-Sheaf Connection):**
Directly inspired by **HilbNets** (*Consistent Geometric Deep Learning via Hilbert Bundles and Cellular Sheaves*; Tandon, Gould, Bhatia, Dominici, Ribeiro, & Battiloro, 2026, `arXiv:2605.06395` — Sakana AI / UPenn / Harvard / Northeastern / Brown) alongside cellular sheaf propagation (Bodnar et al., 2022), `sheaf_seq` decomposes each layer into a base-space cellular sheaf frame feeding an operator-valued Hilbert fiber ($S_t \in \mathbb{R}^{H \times P \times P}$). On the causal chain/tree graph, $p^{(l)}_{t-1}$ acts as the prior transported section predicted from $[0, t-1]$ onto node $t$. The difference $\delta_t = x^{(l)}_t - p^{(l)}_{t-1}$ is the **sheaf coboundary (transport mismatch / surprisal)** — what the bottom-up multi-scale past *failed* to predict at byte $t$, compensating for dyadic boundary shifts ("sampling jitter" across $t \bmod 2^k$). Adding $W_{\text{cob}}^{(l)} \delta_t$ injects high-frequency boundary surprise straight into `x_frame`, so the `GDelta` operator fiber receives both **accumulated hierarchy ($W_{\text{mix}} p_t$)** and **novel local deviation ($\delta_t$)**.

---

### Step 4 of Layer $l$ — Rank-$P$ Selective-Erase `Gated Delta-Rule` (`GDelta`, $P = 32$)

Given `u_mem` $\in \mathbb{R}^{T \times d}$:
1. **Linear Projections + $K=4$ Causal Depthwise Conv:**
   $$[\hat{k}^{\text{pre}}, \hat{v}^{\text{pre}}] = \mathrm{DWConv}_4\!\big(W_k^{(l)} u_{\text{mem}}^{(l)},\; W_v^{(l)} u_{\text{mem}}^{(l)}\big) \in \mathbb{R}^{T \times 2 H P}$$
   Reshaped into $H$ heads of width $P = 32$: $\hat{k}_t \in \mathbb{R}^{H \times P}$, $v_t \in \mathbb{R}^{H \times P}$.
2. **`V0-lerp` Value Residual Anchoring ($l \ge 1$):**
   Mixes each deeper layer's value with Layer $0$'s raw value $v^{(0)}_t$ via a low-rank gate ($r_v \ll d$) to stabilize retrieval paths across depth:
   $$g_{v, t}^{(l)} = \sigma\!\big(W_{v,\text{up}}^{(l)} W_{v,\text{down}}^{(l)} u_{\text{mem}, t}^{(l)}\big) \in (0, 1)^H, \qquad v_t^{(l)} \leftarrow v_t^{(l)} + g_{v,t}^{(l)} \odot (v_t^{(0)} - v_t^{(l)})$$
3. **$L_2$ Key Normalization & Scalar Head Gates:**
   $$k_t = \frac{\hat{k}_t}{\|\hat{k}_t\|_2} \in \mathbb{S}^{P-1}, \qquad a_t = \sigma(W_f^{(l)} u_{\text{mem}, t}^{(l)}) \in (0,1)^H, \qquad \beta_t = \sigma(W_\beta^{(l)} u_{\text{mem}, t}^{(l)} + b_\beta^{(l)}) \in (0,1)^H$$
4. **Online Rank-1 Delta-Rule Fast-Weight Recurrence (`gdelta_core`):**
   With $S_{-1} = 0$, $k_{-1} = 0$, for each head $h \in \{1..H\}$ at step $t$:
   $$\begin{aligned}
   S_t^{\text{dec}} &= a_t S_{t-1} & &\text{(learned forgetting of prior state)} \\
   \hat{v}_t &= S_t^{\text{dec}} k_{t-1} & &\text{(what memory already predicts for key } k_{t-1}\text{)} \\
   S_t &= S_t^{\text{dec}} + \beta_t (v_t - \hat{v}_t) k_{t-1}^\top & &\text{(rank-1 selective erase + write error } v_t - \hat{v}_t\text{)} \\
   r_t &= S_t k_t \in \mathbb{R}^P & &\text{(associative recall at query } k_t\text{)}
   \end{aligned}$$
   Rewriting the state update in operator form:
   $$S_t = a_t S_{t-1}\!\big(I - \beta_t k_{t-1} k_{t-1}^\top\big) + \beta_t v_t k_{t-1}^\top$$
   Notice $(I - \beta k k^\top)$ is a **generalized Householder / rank-1 projector**: along direction $k_{t-1}$ (which is unit norm $\|k_{t-1}\|_2 = 1$), the old association decays by $(1 - \beta_t)$ while **all $P-1$ orthogonal key directions in $\mathbb{R}^P$ remain completely untouched**. By contrast, pure Hebbian binding ($S_t = a_t S_{t-1} + \beta_t v_t k_{t-1}^\top$) cannot selectively overwrite an old key without distorting all stored associations!
5. **Why `P = 32` Matters & Why `sigmoid` Beat `log_gated`:**
   - Moving $P: 16 \to 32$ at fixed matrix projection budget $D = H \cdot P$ keeps parameter count unchanged ($3dD$) while **doubling** total associative state capacity $H P^2 = D P$ and fitting one warp per head (`32 × 32` floats = $4\text{ KB}$ in registers!).
   - Replacing additive `sigmoid` decay with Mamba-2 `log_gated` regressed `+0.0074 BPB` (`v11b`) because byte-level additive `sigmoid` triggers clean morphological scratchpad resets on `SpacePunct` boundaries, preventing intra-word key interference (`head_k_PR`: `5.25` vs `3.22`).
6. **Memory Readout Projection:**
   $$u_{\text{mem\_out}}^{(l)} = \mathrm{PeriMixNorm}_l\!\Big(\gamma_{\text{mem}}^{(l)} \odot W_o^{(l)} \mathrm{Norm}_l(r^{(l)})\Big), \qquad x_{\text{post}}^{(l)} = x_{\text{frame}}^{(l)} + u_{\text{mem\_out}}^{(l)}$$

---

### Step 5 of Layer $l$ — `Peri-LN` `SwiGLU` FFN & Depth-Variance Stability
$$u_{\text{ffn}}^{(l)} = \mathrm{FFNNorm}_l(x_{\text{post}}^{(l)}), \qquad [p, q] = W_{\text{ffn,in}}^{(l)} u_{\text{ffn}}^{(l)} \in \mathbb{R}^{2d}$$
$$h^{(l+1)} = x_{\text{post}}^{(l)} + \mathrm{PeriFFNNorm}_l\!\Big(W_{\text{ffn,out}}^{(l)} \big(\mathrm{SiLU}(p) \odot q\big)\Big)$$

**Why `Peri-LN` Unlocks Depth Scaling (`L=6` > `L=3`, `L=8` Ready):**
In standard `Pre-LN`, unnormalized branch outputs accumulate over $3L$ residual additions ($u_{\text{frame}}, u_{\text{mem}}, u_{\text{ffn}}$ per layer), causing deep residual RMS norms to grow exponentially and starving early-layer trees. **Peri-LN** places a learned `RMSNorm` on **every sub-branch output** initialized to:
$$\text{scale}_{\text{init}} = (3L)^{-1/2}$$
So at initialization, $\sum_{m=1}^{3L} \mathrm{Var}(u_m) \approx 3L \cdot \frac{1}{3L} = 1$, keeping stream RMS flat ($\sim 0.7..0.9$) and gradient magnitudes balanced across depth.

---

### Stage 6 — Readout, `MTP-4`, `Muon`, and `SWA`
- **Inference Head (`aux_weight=0.0`):** Only final-layer `StreamNorm_{L-1}(h^{(L)})` feeds the untied output linear head $W_{\text{head}} \in \mathbb{R}^{259 \times d}$.
- **Training-Only `MTP-4` (`mtp_k=4, mtp_weight=0.3`):** Three lightweight training-only RMSNorm+Linear adapters predict $x_{t+2}, x_{t+3}, x_{t+4}$ from $h^{(L)}_t$ through the shared head, forcing the Fenwick + `GDelta` state to plan multi-byte word/morpheme chunks ahead with **zero inference overhead**.
- **Optimizer (`Muon + AdamW`):**
  - Matrix weights (including `rot_free`'s batched $3\times 3$ frames and `fusion_gate`, `byte_stem_in/out`, `sheaf_cob`, `hmem_k/v/o`, `ffn`, `head`) use **Muon** (Newton-Schulz $5$-step orthogonalized momentum, `lr=0.02`, `wd=0.01`).
  - Vector norms, `1D` biases, scalar/head gates (`hmem_beta_gate`, `hmem_forget_gate`, `v0_gate`, `dense_alpha`), conv taps (`*_conv_*`), embeddings, and `MTP` adapters use **AdamW** (`lr=1e-3`).
- **Tail `SWA` (`swa_frac=0.20, swa_every=25`):** Uniformly averages checkpoints over the last 20% of cosine decay.

---

## 4. CUDA Triton `GDelta` Chunked-16 Warp Adjoint & `OPERA_TRITON_CUSTOM_OP=1`

Why `OPERA-v11` runs fast & gradient-exact on CUDA (`opera_lm/triton_kernel.py`):
- **`gdelta_triton` (`P in {4, 8, 16, 32}`):** Each Triton program owns one `(b, h)` head (`1` or `2` warps), holding the entire $P \times P$ matrix $S$ ($32 \times 32 = 4\text{ KB}$) in registers across all $T$ steps in **one kernel launch per layer**.
- **Checkpointed Backward (`CKPT = 16`):** Only every 16th state $S_{16c}$ is saved to HBM; backward replays $16$-step micro-chunks in registers and sweeps reverse-time adjoints analytically without storing $T$ copies of $[P, P]$.
- **`OPERA_TRITON_CUSTOM_OP=1`:** Registers `opera::fused_node`, `opera::fused_act`, and `opera::gdelta` as opaque `torch.library.custom_op`s with explicit `register_fake` shapes and `register_autograd` backward ops, guaranteeing `torch.compile` never drops `rot_free` gradients (`rel grad err <= 6.5e-6` on A100).

---

## 5. Exact $O(\log T)$ Incremental Decoding (`OperaDecoder`): Worked Example $t = 1 \dots 8$

During generation (`opera_lm/incremental.py`), `OperaDecoder` maintains a stack of at most $\lfloor \log_2 t \rfloor + 1$ pending dyadic tree nodes per layer (`carry` / binary carry-addition) + a $4$-byte conv buffer + the single $H \times P \times P$ `GDelta` state:

| Step $t$ | Binary $(t)$ | Dyadic Carries Upon Receiving Leaf $x_t$ | Stored Stack (MSB $\to$ LSB) | Compose Calls | Prefix Readout Fold ($p_t$) |
|---:|---:|---|---|---:|---|
| `1` | `0001` | Push $L_0$ (`[1]`) | `[B_1]` | `0` | $B_1$ |
| `2` | `0010` | Merge $[B_1, L_0] \to B_2$ (`[1..2]`) | `[B_2]` | `1` | $B_2$ |
| `3` | `0011` | Push $L_0$ (`[3]`) | `[B_2, B_1]` | `1` | $\mathcal{C}_\theta(B_2, B_1)$ |
| `4` | `0100` | Merge $[B_1, L_0] \to B'_2$; Merge $[B_2, B'_2] \to B_4$ | `[B_4]` | `2` | $B_4$ |
| `5` | `0101` | Push $L_0$ | `[B_4, B_1]` | `1` | $\mathcal{C}_\theta(B_4, B_1)$ |
| `6` | `0110` | Merge $[B_1, L_0] \to B'_2$ | `[B_4, B'_2]` | `1` | $\mathcal{C}_\theta(B_4, B'_2)$ |
| `7` | `0111` | Push $L_0$ | `[B_4, B'_2, B_1]` | `2` | $\mathcal{C}_\theta(\mathcal{C}_\theta(B_4, B'_2), B_1)$ |
| `8` | `1000` | Merge $3\times$ bottom-up $\to B_8$ | `[B_8]` | **`3`** | $B_8$ |

Amortized carry updates = **$1$ compose/token**; prefix readout fold = **at most $\lfloor \log_2 t \rfloor$ composes/token**; `GDelta` memory = **strict $O(1)$ per token**. Total decoding cost per byte is **$O(L \log T)$** with zero KV cache!

---

## 6. Head-to-Head Architecture Comparison

| Property | Transformer (`RoPE + QKNorm`) | Pure Linear RNN / SSM (`Mamba` / `GDelta`) | **OPERA-v11 (*Position as Structure*)** |
|---|---|---|---|
| **Positional Encoding** | Explicit RoPE phases (`theta = 10000^{-2i/d}`) | Implicit exponential decay only | **None** — exact binary Fenwick circuit shape |
| **Token Mix Complexity** | $O(T^2)$ train, $O(T)$ per decoded step | $O(T)$ train, $O(1)$ per decoded step | $O(T \log T)$ train, $O(\log T)$ per decoded step |
| **KV / State Footprint** | $O(L T d)$ (grows linearly with $T$) | $O(L H P^2)$ ($O(1)$ in $T$) | $O(L(H P^2 + d \log T))$ (practically $O(1)$ in $T$) |
| **Multi-Scale Hierarchy** | Flat all-to-all across tokens | Fixed exponential kernel | Explicit dyadic spans $2^0, 2^1, \dots, 2^{\lfloor \log_2 T \rfloor}$ + sheaf surprise |
| **Length Extrapolation (`4×`)** | Degrades past $T_{\text{train}}$ (`1.06×–1.09×` BPB) | Depends on decay calibration | **Improves (`0.934×–0.987×` BPB at `4k`!)** |

---

## 7. Quick Reviewer & Defense Q&A

1. ***"Isn't the binary carry readout non-translation-invariant if I shift a phrase by 1 byte?"***
   Only if a model fails to stabilize across dyadic cuts (`[0..7]` vs `[0..8]`). Look at our empirical tests: (`i`) `causal sheaf coboundary` $x_t - p_{t-1}$ and sequential `GDelta` run **token-synchronously** at step $1$, normalizing local shifts; (`ii`) `downsweep` + `sheaf_seq` beat shift-invariant pure `GDelta` (`gdnotree` / `gd_p8`) **and** shift-equivariant `RoPE` Transformers on both FineWeb (`−0.055..−0.063 BPB`) and $24$-doc held-out probes across **every** lag category (`rep<=32`, `rep33..256`, `rep257..1024`, `novel`, `WordStart`, `MidWord`, `SpacePunct`).
2. ***"Wait — if you evaluate with `pe=none`, could OPERA only win because Transformers struggle on raw bytes?"***
   No. In `OPERA_v11_Scale_done.ipynb` §7 (`fineweb_tok_T1024_4GB`, `V = 16,384` BPE tokens), **`OPERA-v10tok` (`512x3`, `byte_stem_dim=0`) landed `-0.0087 BPB` below the `RoPE + QK-Norm + Muon` BPE Transformer scaling law at matched compute (`1.1839` vs `1.1926`, `1.13×` compute efficiency)** and achieved **`0.95×` length extrapolation** on BPE tokens too.
3. ***"Why keep the tree if `GDelta` $P=32$ is already a strong recurrent memory?"***
   Our `gd_p8` vs `OPERA-v10/v11` comparisons and the dedicated `tree_mode='off'` (`gdnotree`) multi-scale ladder isolate the tree directly: Layer-0 `GDelta` keys without Fenwick multi-scale context collapse into low-rank local hashes (`PR` drops dramatically), and removing the tree at iso-parameters regresses held-out BPB consistently.
4. ***"What happened to the Clifford geometric product (`s_L v_R + s_R v_L + v_L x v_R`)?"***
   Pre-registered 3-seed ablations proved that the cross-product term added variance and interference (`1.8356` vs `1.8153 BPB` at `d512`), so `OPERA-v11` cleanly sets `node_product='none'` and `trim_fusion_gate=True`. What survived from $\mathrm{Cl}^+(3)$ is the **4D block-diagonal scalar + 3-vector representation** and the per-block $3 \times 3$ learned linear frames $R_L, R_R, R_O$.
5. ***"Why `hmem_decay='sigmoid'` instead of Mamba-2's `exp(-exp(A) * softplus(...))`?"***
   Controlled Step-2 ablation `v11b` (`+0.0074 BPB` regression) showed unbounded log-linear decay prevented fast `SpacePunct` head resets, causing intra-word keys to collide (`head_k_PR` dropped `4.13 → 3.22`). Bounded additive `sigmoid` preserves functional word-boundary resets while retaining long-horizon heads (`38/111` heads maintain half-lives $>64$ bytes).
