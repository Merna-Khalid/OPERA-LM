"""Fenwick-incremental decoding: O(log T) per generated token.

The naive sampler (see opera_generate.py) re-runs the full forward for
every generated token: O(L * T log T) compose nodes per token. That is
pure waste, because the model is exactly causal:

- Tree node (k, j) covers the FIXED span [j*2^k, (j+1)*2^k) and depends
  only on its own leaves, so appending one token never mutates an
  existing node -- it only ADDS <= log2(T) new ancestors per layer.
- Position T's prefix state folds only the <= log2(T+1) Fenwick blocks
  of its own prefix -- all of them already computed.
- Cross-layer mixing (cross_mlp / blend_gate) is position-wise, so the
  next layer's new leaf needs only the new position's prefix state.

`OperaDecoder` keeps only each layer's Fenwick frontier (at most one
unpaired node per level, <= log2(T) + 1 per layer, plus the fixed-size
memories) and pays O(L log T) compose nodes per appended token (~T/x
less than re-forwarding; ~100x at T=512), which is what makes CPU
inference interactive. Decoder state grows as log T, not T.

Scope: fold_mode='left' (the incumbent) with shared fold rotors,
use_metal=False, batch size 1, eval mode. Every compose/gate/norm call
is dispatched to the model's own modules in the same order as the
batched path, so per-position logits match a full forward up to float
op-reordering (asserted in opera_lm.selftest).
"""
import torch
import torch.nn.functional as F

from .model import (sinusoidal_pos_enc, rotor_pos_tables, apply_rotor_pe,
                    level_sin_enc, inject_geometry)


def fenwick_blocks_of(L):
    """Fenwick decomposition of the prefix of length L: [(level, node)],
    largest block first -- row L-1 of model.fenwick_blocks' table,
    computed without building the whole table."""
    blocks = []
    start = 0
    rem = L
    k = rem.bit_length() - 1
    while rem > 0:
        size = 1 << k
        if size <= rem:
            blocks.append((k, start >> k))
            start += size
            rem -= size
        k -= 1
    return blocks


def _can_use_fast_engine(model):
    """Strict guard selecting the canonical sheaf_seq/clean_split + gdelta family."""
    if getattr(model, 'chunk_mode', 'none') != 'none':
        return False
    if getattr(model, 'pe_mode', 'none') != 'none':
        return False
    if getattr(model, 'head_mode', 'stream') != 'stream':
        return False
    bm = getattr(model, 'block_mode', 'coupled')
    if bm not in ('sheaf_seq', 'clean_split'):
        return False
    if not getattr(model, 'peri_ln', False):
        return False
    if getattr(model, 'peri_cob_norm', None) is not None:
        return False
    if getattr(model, 'hmem_rule', 'hebbian') != 'gdelta':
        return False
    if getattr(model, 'hmem_nb', 0) <= 0:
        return False
    if getattr(model, 'hmem_decay', 'none') != 'gated':
        return False
    if getattr(model, 'hmem_forget_gate_down', None) is not None:
        return False
    if getattr(model, 'hmem_kda_decay', False):
        return False
    if getattr(model, 'hmem_key_src', 'current') != 'current':
        return False
    if getattr(model, 'hmem_q_proj', None) is not None:
        return False
    if getattr(model, 'hmem_q_head', None) is not None:
        return False
    if getattr(model, 'hmem_lattice', False):
        return False
    if getattr(model, 'hmem_cms', None) is not None:
        return False
    if getattr(model, 'hmem_og', None) is not None:
        return False
    if getattr(model, 'hmem_og_gate_up', None) is not None:
        return False
    if getattr(model, 'hmem_rank', 0) != 0:
        return False
    if getattr(model, 'peri_mem_norm', None) is not None:
        return False
    if getattr(model, 'hmem_head_norm', False):
        return False
    if getattr(model, 'ffn_in', None) is None:
        return False
    if getattr(model, 'ffn_type', 'swiglu') != 'swiglu':
        return False
    if getattr(model, 'ffn_conv_w', None) is not None:
        return False
    if getattr(model, 'ctx_trace_g', None) is not None:
        return False
    if getattr(model, 'mem_mode', 'none') != 'none':
        return False
    if getattr(model, 'tree_branch_gain', None) is not None:
        return False
    ds_mode = getattr(model, 'dense_stream', False)
    if ds_mode not in (False, True, 'convex'):
        return False
    if getattr(model, 'tree_mode', 'on') != 'off':
        if getattr(model, 'node_product', 'quat') != 'none':
            return False
        if not getattr(model, 'trim_fusion_gate', False):
            return False
        if getattr(model, 'lock_mode', 'none') != 'none':
            return False
        if getattr(model, 'norm_mode', 'layer') != 'layer':
            return False
        if getattr(model, 'act_mode', 'tanh') != 'tanh':
            return False
        if getattr(model, 'state_tie', False):
            return False
        if model.d != model.d_model:
            return False
        if getattr(model, 'tree_in', None) is not None:
            return False
        if getattr(model, 'tree_out', None) is not None:
            return False
        if getattr(model, 'tree_disent_up', None) is not None:
            return False
        if getattr(model, 'tree_lattice', False):
            return False
        if getattr(model, 'fold_theta', None) is not None:
            return False
        if getattr(model, 'fold_h0', None) is not None:
            return False
        if getattr(model, 'fold_gate_bias', None) is not None:
            return False
        if getattr(model, 'fold_join_gain', None) is not None:
            return False
        if getattr(model, 'readout_mode', 'none') != 'none':
            return False
        if getattr(model, 'fenwick_attn_heads', 0) != 0:
            return False
        if getattr(model, 'fenwick_loglin', False):
            return False
        if getattr(model, 'fusion_gate_fold', None) is not None:
            return False
        if getattr(model, 'quat_fold', None) is not None:
            return False
        if getattr(model, 'node_mix_up', None) is not None:
            return False
        if getattr(model, 'res_logit', None) is not None:
            return False
        if getattr(model, 'lc_U', None) is not None:
            return False
        if getattr(model, 'fold_innov_up', None) is not None:
            return False
        if getattr(model, 'homeo_mode', 'off') not in ('off', 'none'):
            return False
    return True


class _FastStepEngine:
    """Fused, zero-allocation single-step decode engine for OperaDecoder.

    Eliminates per-call Python dispatch overhead via:
      1. Pre-packed read-only fused linear projections & transposed conv weights.
      2. Optional O(1)-carry Fenwick prefix fold caching (`cache_fold=True`).
      3. Static-address tensor buffers + optional fused Triton single-step
         kernels on CUDA.
      4. Optional per-carry-depth `torch.cuda.CUDAGraph` capture & replay
         keyed on `(ctz(t+1), has_high)`.
    """

    def __init__(self, dec, cache_fold=False, cuda_graph=False):
        self.dec = dec
        m = dec.model
        self.m = m
        self.dev = dec.device
        self.is_cuda = (self.dev.type == 'cuda')
        self.cache_fold = bool(cache_fold) and (getattr(m, 'tree_mode', 'on') != 'off')
        self.use_cuda_graph = bool(cuda_graph) and self.is_cuda
        self.L = m.num_layers
        self.d = m.d_model
        self.nb = m.nb
        self.H = m.hmem_nb
        self.P = m.hmem_delta_p
        self.D = self.H * self.P
        self.tree_on = (getattr(m, 'tree_mode', 'on') != 'off')
        self.sheaf_seq = (m.block_mode == 'sheaf_seq')
        self.has_stem = (getattr(m, 'byte_stem_dim', 0) > 0)
        self.has_sconv = (getattr(m, 'stream_conv_w', None) is not None)
        self.has_hconv = (getattr(m, 'hmem_conv', 0) > 0)
        self.has_v0 = bool(getattr(m, 'hmem_v0_lerp', False))
        self.ds_mode = getattr(m, 'dense_stream', False)
        self.has_triton = False
        self._decode_node_v3 = None
        self._decode_gdelta_step = None
        if self.is_cuda:
            try:
                from .triton_kernel import (
                    triton_available,
                    decode_node_v3_triton,
                    decode_gdelta_step_triton,
                )
                if triton_available():
                    self.has_triton = True
                    self._decode_node_v3 = decode_node_v3_triton
                    self._decode_gdelta_step = decode_gdelta_step_triton
            except Exception:
                self.has_triton = False

        dtype = m.word_emb.weight.dtype
        self.dtype = dtype

        # Pre-pack read-only fused weights & kernel-ready contiguous tensors
        self.R_LR_T = []
        self.R_O_T = []
        self.Rl_flat = []
        self.Rr_flat = []
        self.Ro_flat = []
        self.fg_W = []
        self.fg_b = []
        self.comp_nw_f = []
        self.comp_nb_f = []
        self.comp_eps = []
        self.mix_cob_W = []
        self.hmem_fused_W = []
        self.hmem_conv_wt = []
        self.sconv_wt = []
        self.ds_w = []
        self.rv = m.hmem_v0_rank if self.has_v0 else 0
        self.beta_max = float(m.hmem_delta_beta_max)
        with torch.no_grad():
            for l in range(self.L):
                if self.tree_on:
                    RL, RR, RO = dec.rots[l]
                    self.R_LR_T.append(
                        torch.cat([RL.transpose(-1, -2), RR.transpose(-1, -2)], dim=0)
                        .to(dtype=dtype).contiguous())
                    self.R_O_T.append(RO.transpose(-1, -2).to(dtype=dtype).contiguous())
                    self.Rl_flat.append(RL.reshape(self.nb, 9).float().contiguous())
                    self.Rr_flat.append(RR.reshape(self.nb, 9).float().contiguous())
                    self.Ro_flat.append(RO.reshape(self.nb, 9).float().contiguous())
                    self.fg_W.append(m.fusion_gate[l].weight)
                    self.fg_b.append(m.fusion_gate[l].bias)
                    ln = m.comp_norm[l]
                    self.comp_nw_f.append(ln.weight.float().contiguous())
                    self.comp_nb_f.append(ln.bias.float().contiguous())
                    self.comp_eps.append(float(ln.eps))
                if self.sheaf_seq:
                    self.mix_cob_W.append(
                        torch.cat([m.mix_out[l].weight, m.sheaf_cob[l].weight], dim=1).contiguous())
                else:
                    self.mix_cob_W.append(m.mix_out[l].weight)
                ws = [
                    m.hmem_k[l].weight,
                    m.hmem_v[l].weight,
                    m.hmem_forget_gate[l].weight,
                    m.hmem_beta_gate[l].weight,
                ]
                if self.has_v0 and l > 0:
                    ws.append(m.hmem_v0_gate_down[l - 1].weight)
                self.hmem_fused_W.append(torch.cat(ws, dim=0).contiguous())
                if self.has_hconv:
                    self.hmem_conv_wt.append(m.hmem_conv_w[l].float().t().contiguous())
                if self.has_sconv:
                    self.sconv_wt.append(m.stream_conv_w[l].float().t().contiguous())
                if self.ds_mode and l > 0:
                    raw_ds = m.dense_alpha[l - 1].float()
                    self.ds_w.append(
                        torch.softmax(raw_ds, dim=0) if self.ds_mode == 'convex' else raw_ds)
            if self.has_stem:
                self.bstem_wu_t = m.byte_stem_conv_u.float().t().contiguous()
                self.bstem_wv_t = m.byte_stem_conv_v.float().t().contiguous()

        # Static-address metadata & scratch buffers (CUDA-Graph safe)
        self._step_meta_gpu = torch.zeros(2, dtype=torch.long, device=self.dev)
        self._step_meta_cpu = torch.zeros(2, dtype=torch.long)
        if self.is_cuda:
            try:
                self._step_meta_cpu = self._step_meta_cpu.pin_memory()
            except Exception:
                pass
        self._max_levels = 20
        self._pend_buf = torch.zeros(self.L, self._max_levels, self.d, dtype=dtype, device=self.dev)
        self._fold_buf = (
            torch.zeros(self.L, self._max_levels, self.d, dtype=dtype, device=self.dev)
            if self.cache_fold else None)
        self._pair_buf = torch.empty(2 * self.d, dtype=dtype, device=self.dev)
        self._node_out_buf = torch.empty(1, self.d, dtype=dtype, device=self.dev)
        self._v0_buf = torch.zeros(self.H, self.P, dtype=torch.float32, device=self.dev)
        self._r_buf = torch.empty(self.D, dtype=torch.float32, device=self.dev)
        self._logits_buf = torch.empty(m.head.out_features, dtype=dtype, device=self.dev)
        self._graphs = {}
        self._capture_stream = torch.cuda.Stream(device=self.dev) if self.use_cuda_graph else None
        self._synced_t = -1
        self._ensure_conv_buffers()

    def reset(self):
        self._pend_buf.zero_()
        if self._fold_buf is not None:
            self._fold_buf.zero_()
        self._v0_buf.zero_()
        self._ensure_conv_buffers()
        self._synced_t = 0
        self.dec.fold_cache = [[] for _ in range(self.L)] if self.cache_fold else None

    def _grow_levels(self, new_max):
        extra = new_max - self._max_levels
        if extra <= 0:
            return
        z = torch.zeros(self.L, extra, self.d, dtype=self.dtype, device=self.dev)
        self._pend_buf = torch.cat([self._pend_buf, z], dim=1)
        if self._fold_buf is not None:
            self._fold_buf = torch.cat([self._fold_buf, z.clone()], dim=1)
        self._max_levels = new_max
        self._graphs.clear()

    def _ensure_conv_buffers(self):
        d = self.dec
        m = self.m
        if self.has_stem:
            ds = m.byte_stem_dim
            if d.bstem_uhist is None:
                d.bstem_uhist = torch.zeros(
                    m.byte_stem_conv_u.shape[1], ds, dtype=torch.float32, device=self.dev)
            if d.bstem_vhist is None:
                d.bstem_vhist = torch.zeros(
                    m.byte_stem_conv_v.shape[1], ds, dtype=torch.float32, device=self.dev)
        if self.has_sconv:
            Ks = m.stream_conv_w[0].shape[1]
            for l in range(self.L):
                if d.sconv_hist[l] is None:
                    d.sconv_hist[l] = torch.zeros(
                        Ks, self.d, dtype=torch.float32, device=self.dev)
        if self.has_hconv:
            Kh = m.hmem_conv_w[0].shape[1]
            Ch = m.hmem_conv_w[0].shape[0]
            for l in range(self.L):
                if d.hmem_yhist[l] is None:
                    d.hmem_yhist[l] = torch.zeros(
                        Kh, Ch, dtype=torch.float32, device=self.dev)
        if self.sheaf_seq:
            for l in range(self.L):
                if d.sheaf_prev_prefix[l].dtype != self.dtype:
                    d.sheaf_prev_prefix[l] = d.sheaf_prev_prefix[l].to(self.dtype)

    def _compose_vec(self, h_l, h_r, l):
        self._pair_buf[:self.d].copy_(h_l)
        self._pair_buf[self.d:].copy_(h_r)
        g_logits = F.linear(self._pair_buf, self.fg_W[l], self.fg_b[l])
        if self.has_triton:
            self._decode_node_v3(
                h_l, h_r,
                self.Rl_flat[l], self.Rr_flat[l], self.Ro_flat[l],
                g_logits, self.comp_nw_f[l], self.comp_nb_f[l], self.comp_eps[l],
                out_buf=self._node_out_buf,
            )
            return self._node_out_buf[0].clone()
        g = torch.sigmoid(g_logits).view(2, self.nb)
        hl4 = h_l.view(self.nb, 4)
        hr4 = h_r.view(self.nb, 4)
        v_in = torch.cat([hl4[:, 1:], hr4[:, 1:]], dim=0).unsqueeze(1)
        v_rot = torch.bmm(v_in, self.R_LR_T[l]).squeeze(1)
        v0, v1 = v_rot[:self.nb], v_rot[self.nb:]
        g0, g1 = g[0], g[1]
        fs = g0 * hl4[:, 0] + g1 * hr4[:, 0]
        fv_in = (g0.unsqueeze(-1) * v0 + g1.unsqueeze(-1) * v1).unsqueeze(1)
        fv = torch.bmm(fv_in, self.R_O_T[l]).squeeze(1)
        p = torch.cat([fs.unsqueeze(-1), fv], dim=-1).reshape(self.d)
        z = F.layer_norm(p.float(), (self.d,), self.comp_nw_f[l], self.comp_nb_f[l], self.comp_eps[l])
        return (torch.tanh(z) + 0.1 * z).to(self.dtype)

    def _sync_from_decoder(self):
        dec = self.dec
        t = dec.t
        if t + 1 >= (1 << self._max_levels):
            self._grow_levels(max(self._max_levels + 4, (t + 1).bit_length() + 2))
        self._ensure_conv_buffers()
        if self._synced_t == t:
            return
        # External reset or seek_opera() happened: mirror pend (and fold_cache) into static buffers.
        self._pend_buf.zero_()
        if self._fold_buf is not None:
            self._fold_buf.zero_()
        if self.tree_on:
            for l in range(self.L):
                p_list = dec.pend[l]
                for k, v in enumerate(p_list):
                    if v is not None and k < self._max_levels:
                        self._pend_buf[l, k].copy_(v)
                if self.cache_fold:
                    fc_list = getattr(dec, 'fold_cache', None)
                    copied = False
                    if fc_list is not None and len(fc_list) == self.L:
                        for k, v in enumerate(fc_list[l]):
                            if v is not None and k < self._max_levels:
                                self._fold_buf[l, k].copy_(v)
                                copied = True
                    if not copied and t > 0:
                        acc = None
                        for lvl in range(t.bit_length() - 1, -1, -1):
                            if (t >> lvl) & 1:
                                blk = self._pend_buf[l, lvl]
                                acc = blk if acc is None else self._compose_vec(acc, blk, l)
                                self._fold_buf[l, lvl].copy_(acc)
        self._synced_t = t

    def _sync_views_to_decoder(self, n):
        dec = self.dec
        if self.tree_on:
            bl = n.bit_length()
            for l in range(self.L):
                p_row = [self._pend_buf[l, k] if ((n >> k) & 1) else None for k in range(bl)]
                dec.pend[l] = p_row
                dec.count[l] = [n >> k for k in range(bl)]
                dec.last_raw[l] = [None] * bl
                if self.cache_fold:
                    # Only bits strictly below MSB carry forward as reusable left folds
                    msb = bl - 1
                    dec.fold_cache[l] = [
                        self._fold_buf[l, k] if (k < msb and ((n >> k) & 1)) else None
                        for k in range(bl)
                    ]
        dec.t = n
        dec.chunk_pos = n
        self._synced_t = n

    @staticmethod
    def _shift_hist_inplace(buf, new_row):
        K = buf.shape[0]
        for idx in range(K - 1, 0, -1):
            buf[idx].copy_(buf[idx - 1])
        buf[0].copy_(new_row)

    def _run_step_static(self, c, has_high):
        """Graph-capturable forward pass using only static addresses & Python ints (c, has_high)."""
        m = self.m
        dec = self.dec
        d = self.d
        D, H, P = self.D, self.H, self.P

        # Dynamic token embedding lookup (no Python int baked into CUDA graph)
        x = m.word_emb.weight.index_select(0, self._step_meta_gpu[0:1]).squeeze(0)

        if self.has_stem:
            es = F.rms_norm(x, (d,), m.byte_stem_norm.weight, m.byte_stem_norm.eps)
            us, vs = F.linear(
                es, m.byte_stem_in.weight, getattr(m.byte_stem_in, 'bias', None)
            ).chunk(2, dim=-1)
            self._shift_hist_inplace(dec.bstem_uhist, us)
            uc = (us.float() + (dec.bstem_uhist * self.bstem_wu_t).sum(0)).to(us.dtype)
            self._shift_hist_inplace(dec.bstem_vhist, vs)
            vc = (vs.float() + (dec.bstem_vhist * self.bstem_wv_t).sum(0)).to(vs.dtype)
            st_o = F.linear(
                F.silu(uc) * vc, m.byte_stem_out.weight, getattr(m.byte_stem_out, 'bias', None)
            )
            x = x + F.rms_norm(st_o, (d,), m.peri_stem_norm.weight, m.peri_stem_norm.eps)

        shist = [x] if self.ds_mode else None
        for l in range(self.L):
            if self.ds_mode and l > 0:
                w = self.ds_w[l - 1].to(x.dtype)
                acc_ds = w[0] * shist[0]
                for j in range(1, l + 1):
                    acc_ds = acc_ds + w[j] * shist[j]
                x = acc_ds

            if self.has_sconv:
                sc = dec.sconv_hist[l]
                self._shift_hist_inplace(sc, x)
                x = (x.float() + (sc * self.sconv_wt[l]).sum(0)).to(x.dtype)

            if m.tree_in_norm is not None:
                leaf = F.layer_norm(
                    x, (d,), m.tree_in_norm[l].weight, m.tree_in_norm[l].bias, m.tree_in_norm[l].eps
                )
            else:
                leaf = x

            if self.tree_on:
                ins = leaf
                for k in range(c):
                    ins = self._compose_vec(self._pend_buf[l, k], ins, l)
                self._pend_buf[l, c].copy_(ins)
                if has_high:
                    prev_fold = self._fold_buf[l].index_select(0, self._step_meta_gpu[1:2]).squeeze(0)
                    prefix = self._compose_vec(prev_fold, ins, l)
                else:
                    prefix = ins
                self._fold_buf[l, c].copy_(prefix)
            else:
                prefix = leaf

            if self.sheaf_seq:
                prev_p = dec.sheaf_prev_prefix[l]
                diff = leaf - prev_p
                prev_p.copy_(prefix)
                self._pair_buf[:d].copy_(prefix)
                self._pair_buf[d:].copy_(diff)
                fr = F.linear(self._pair_buf, self.mix_cob_W[l])
                x = x + F.rms_norm(fr, (d,), m.peri_tree_norm[l].weight, m.peri_tree_norm[l].eps)
                xh = F.rms_norm(x, (d,), m.hmem_frame_norm[l].weight, m.hmem_frame_norm[l].eps)
            else:
                xh = leaf if getattr(m, 'hmem_in_norm', False) else x

            proj = F.linear(xh, self.hmem_fused_W[l])
            kv_raw = proj[:2 * D]
            fg_raw = proj[2 * D:2 * D + H]
            bg_raw = proj[2 * D + H:2 * D + 2 * H]
            if self.has_hconv:
                yh = dec.hmem_yhist[l]
                self._shift_hist_inplace(yh, kv_raw)
                yc = (kv_raw.float() + (yh * self.hmem_conv_wt[l]).sum(0)).to(kv_raw.dtype)
            else:
                yc = kv_raw

            gv0_logits = None
            if self.has_v0 and l > 0:
                gv0_logits = F.linear(
                    proj[2 * D + 2 * H:],
                    m.hmem_v0_gate_up[l - 1].weight,
                    getattr(m.hmem_v0_gate_up[l - 1], 'bias', None),
                )

            if self.has_triton:
                self._decode_gdelta_step(
                    dec.hmem_M[l], dec.hmem_kprev[l], yc, fg_raw, bg_raw,
                    m.hmem_decay_logit[l], m.hmem_beta_gate[l].bias, self.beta_max,
                    v0_buf=self._v0_buf if self.has_v0 else None,
                    gv0_logits=gv0_logits,
                    is_l0=(l == 0),
                    r_out=self._r_buf,
                )
                r_vec = self._r_buf
            else:
                kr_f = yc[:D].float().view(H, P)
                v = yc[D:].float().view(H, P)
                if self.has_v0:
                    if l == 0:
                        self._v0_buf.copy_(v)
                    else:
                        gv0 = torch.sigmoid(gv0_logits.float())
                        v = v + gv0.unsqueeze(-1) * (self._v0_buf - v)
                k = F.normalize(kr_f, dim=-1)
                a = torch.sigmoid(fg_raw.float() + m.hmem_decay_logit[l].float())
                bt = self.beta_max * torch.sigmoid(bg_raw.float() + m.hmem_beta_gate[l].bias.float())
                S = dec.hmem_M[l]
                kp = dec.hmem_kprev[l]
                S_dec = a.view(H, 1, 1) * S
                v_hat = torch.bmm(S_dec, kp.unsqueeze(-1)).squeeze(-1)
                S_new = S_dec + torch.bmm((bt.unsqueeze(-1) * (v - v_hat)).unsqueeze(-1), kp.unsqueeze(-2))
                S.copy_(S_new)
                kp.copy_(k)
                r_vec = torch.bmm(S_new, k.unsqueeze(-1)).squeeze(-1).reshape(D)

            rn = F.layer_norm(
                r_vec, (D,),
                m.hmem_norm[l].weight.float(),
                m.hmem_norm[l].bias.float(),
                m.hmem_norm[l].eps,
            ).to(prefix.dtype)
            mo = (m.hmem_gain[l] * F.linear(
                rn, m.hmem_o[l].weight, getattr(m.hmem_o[l], 'bias', None)
            )).to(prefix.dtype)

            if self.sheaf_seq:
                x = x + F.rms_norm(mo, (d,), m.peri_mix_norm[l].weight, m.peri_mix_norm[l].eps)
            else:
                mix = F.rms_norm(
                    F.linear(prefix, self.mix_cob_W[l]),
                    (d,), m.peri_tree_norm[l].weight, m.peri_tree_norm[l].eps,
                ) + mo
                x = x + F.rms_norm(mix, (d,), m.peri_mix_norm[l].weight, m.peri_mix_norm[l].eps)

            xf = F.layer_norm(x, (d,), m.ffn_norm[l].weight, m.ffn_norm[l].bias, m.ffn_norm[l].eps)
            fu, fv = F.linear(xf, m.ffn_in[l].weight, getattr(m.ffn_in[l], 'bias', None)).chunk(2, dim=-1)
            fo = F.linear(F.silu(fu) * fv, m.ffn_out[l].weight, getattr(m.ffn_out[l], 'bias', None))
            x = x + F.rms_norm(fo, (d,), m.peri_ffn_norm[l].weight, m.peri_ffn_norm[l].eps)
            if shist is not None:
                shist.append(x)

        sn = m.stream_norm[-1]
        head_in = F.layer_norm(x, (d,), sn.weight, sn.bias, sn.eps)
        lg = F.linear(head_in, m.head.weight, getattr(m.head, 'bias', None))
        if m.logit_scale is not None:
            lg = lg * m.logit_scale
        self._logits_buf.copy_(lg)

    def _run_step_eager_nofold(self, tid, n, c):
        """Eager step path when cache_fold=False (zero fold-cache state overhead)."""
        m = self.m
        dec = self.dec
        d = self.d
        D, H, P = self.D, self.H, self.P
        x = m.word_emb.weight[tid]

        if self.has_stem:
            es = F.rms_norm(x, (d,), m.byte_stem_norm.weight, m.byte_stem_norm.eps)
            us, vs = F.linear(
                es, m.byte_stem_in.weight, getattr(m.byte_stem_in, 'bias', None)
            ).chunk(2, dim=-1)
            self._shift_hist_inplace(dec.bstem_uhist, us)
            uc = (us.float() + (dec.bstem_uhist * self.bstem_wu_t).sum(0)).to(us.dtype)
            self._shift_hist_inplace(dec.bstem_vhist, vs)
            vc = (vs.float() + (dec.bstem_vhist * self.bstem_wv_t).sum(0)).to(vs.dtype)
            st_o = F.linear(
                F.silu(uc) * vc, m.byte_stem_out.weight, getattr(m.byte_stem_out, 'bias', None)
            )
            x = x + F.rms_norm(st_o, (d,), m.peri_stem_norm.weight, m.peri_stem_norm.eps)

        shist = [x] if self.ds_mode else None
        bl = n.bit_length()
        for l in range(self.L):
            if self.ds_mode and l > 0:
                w = self.ds_w[l - 1].to(x.dtype)
                acc_ds = w[0] * shist[0]
                for j in range(1, l + 1):
                    acc_ds = acc_ds + w[j] * shist[j]
                x = acc_ds

            if self.has_sconv:
                sc = dec.sconv_hist[l]
                self._shift_hist_inplace(sc, x)
                x = (x.float() + (sc * self.sconv_wt[l]).sum(0)).to(x.dtype)

            if m.tree_in_norm is not None:
                leaf = F.layer_norm(
                    x, (d,), m.tree_in_norm[l].weight, m.tree_in_norm[l].bias, m.tree_in_norm[l].eps
                )
            else:
                leaf = x

            if self.tree_on:
                ins = leaf
                for k in range(c):
                    ins = self._compose_vec(self._pend_buf[l, k], ins, l)
                self._pend_buf[l, c].copy_(ins)
                acc = None
                for lvl in range(bl - 1, -1, -1):
                    if (n >> lvl) & 1:
                        blk = self._pend_buf[l, lvl]
                        acc = blk if acc is None else self._compose_vec(acc, blk, l)
                prefix = acc
            else:
                prefix = leaf

            if self.sheaf_seq:
                prev_p = dec.sheaf_prev_prefix[l]
                diff = leaf - prev_p
                prev_p.copy_(prefix)
                self._pair_buf[:d].copy_(prefix)
                self._pair_buf[d:].copy_(diff)
                fr = F.linear(self._pair_buf, self.mix_cob_W[l])
                x = x + F.rms_norm(fr, (d,), m.peri_tree_norm[l].weight, m.peri_tree_norm[l].eps)
                xh = F.rms_norm(x, (d,), m.hmem_frame_norm[l].weight, m.hmem_frame_norm[l].eps)
            else:
                xh = leaf if getattr(m, 'hmem_in_norm', False) else x

            proj = F.linear(xh, self.hmem_fused_W[l])
            kv_raw = proj[:2 * D]
            fg_raw = proj[2 * D:2 * D + H]
            bg_raw = proj[2 * D + H:2 * D + 2 * H]
            if self.has_hconv:
                yh = dec.hmem_yhist[l]
                self._shift_hist_inplace(yh, kv_raw)
                yc = (kv_raw.float() + (yh * self.hmem_conv_wt[l]).sum(0)).to(kv_raw.dtype)
            else:
                yc = kv_raw

            gv0_logits = None
            if self.has_v0 and l > 0:
                gv0_logits = F.linear(
                    proj[2 * D + 2 * H:],
                    m.hmem_v0_gate_up[l - 1].weight,
                    getattr(m.hmem_v0_gate_up[l - 1], 'bias', None),
                )

            if self.has_triton:
                self._decode_gdelta_step(
                    dec.hmem_M[l], dec.hmem_kprev[l], yc, fg_raw, bg_raw,
                    m.hmem_decay_logit[l], m.hmem_beta_gate[l].bias, self.beta_max,
                    v0_buf=self._v0_buf if self.has_v0 else None,
                    gv0_logits=gv0_logits,
                    is_l0=(l == 0),
                    r_out=self._r_buf,
                )
                r_vec = self._r_buf
            else:
                kr_f = yc[:D].float().view(H, P)
                v = yc[D:].float().view(H, P)
                if self.has_v0:
                    if l == 0:
                        self._v0_buf.copy_(v)
                    else:
                        gv0 = torch.sigmoid(gv0_logits.float())
                        v = v + gv0.unsqueeze(-1) * (self._v0_buf - v)
                k = F.normalize(kr_f, dim=-1)
                a = torch.sigmoid(fg_raw.float() + m.hmem_decay_logit[l].float())
                bt = self.beta_max * torch.sigmoid(bg_raw.float() + m.hmem_beta_gate[l].bias.float())
                S = dec.hmem_M[l]
                kp = dec.hmem_kprev[l]
                S_dec = a.view(H, 1, 1) * S
                v_hat = torch.bmm(S_dec, kp.unsqueeze(-1)).squeeze(-1)
                S_new = S_dec + torch.bmm((bt.unsqueeze(-1) * (v - v_hat)).unsqueeze(-1), kp.unsqueeze(-2))
                S.copy_(S_new)
                kp.copy_(k)
                r_vec = torch.bmm(S_new, k.unsqueeze(-1)).squeeze(-1).reshape(D)

            rn = F.layer_norm(
                r_vec, (D,),
                m.hmem_norm[l].weight.float(),
                m.hmem_norm[l].bias.float(),
                m.hmem_norm[l].eps,
            ).to(prefix.dtype)
            mo = (m.hmem_gain[l] * F.linear(
                rn, m.hmem_o[l].weight, getattr(m.hmem_o[l], 'bias', None)
            )).to(prefix.dtype)

            if self.sheaf_seq:
                x = x + F.rms_norm(mo, (d,), m.peri_mix_norm[l].weight, m.peri_mix_norm[l].eps)
            else:
                mix = F.rms_norm(
                    F.linear(prefix, self.mix_cob_W[l]),
                    (d,), m.peri_tree_norm[l].weight, m.peri_tree_norm[l].eps,
                ) + mo
                x = x + F.rms_norm(mix, (d,), m.peri_mix_norm[l].weight, m.peri_mix_norm[l].eps)

            xf = F.layer_norm(x, (d,), m.ffn_norm[l].weight, m.ffn_norm[l].bias, m.ffn_norm[l].eps)
            fu, fv = F.linear(xf, m.ffn_in[l].weight, getattr(m.ffn_in[l], 'bias', None)).chunk(2, dim=-1)
            fo = F.linear(F.silu(fu) * fv, m.ffn_out[l].weight, getattr(m.ffn_out[l], 'bias', None))
            x = x + F.rms_norm(fo, (d,), m.peri_ffn_norm[l].weight, m.peri_ffn_norm[l].eps)
            if shist is not None:
                shist.append(x)

        sn = m.stream_norm[-1]
        head_in = F.layer_norm(x, (d,), sn.weight, sn.bias, sn.eps)
        lg = F.linear(head_in, m.head.weight, getattr(m.head, 'bias', None))
        if m.logit_scale is not None:
            lg = lg * m.logit_scale
        return lg

    def _snapshot_state(self):
        dec = self.dec
        snap = {
            'pend': self._pend_buf.clone(),
            'fold': self._fold_buf.clone() if self._fold_buf is not None else None,
            'v0': self._v0_buf.clone(),
            'bu': dec.bstem_uhist.clone() if self.has_stem else None,
            'bv': dec.bstem_vhist.clone() if self.has_stem else None,
            'sconv': [t.clone() for t in dec.sconv_hist] if self.has_sconv else None,
            'yhist': [t.clone() for t in dec.hmem_yhist] if self.has_hconv else None,
            'M': [t.clone() for t in dec.hmem_M],
            'kp': [t.clone() for t in dec.hmem_kprev],
            'pp': [t.clone() for t in dec.sheaf_prev_prefix] if self.sheaf_seq else None,
        }
        return snap

    def _restore_state(self, snap):
        dec = self.dec
        self._pend_buf.copy_(snap['pend'])
        if self._fold_buf is not None and snap['fold'] is not None:
            self._fold_buf.copy_(snap['fold'])
        self._v0_buf.copy_(snap['v0'])
        if self.has_stem:
            dec.bstem_uhist.copy_(snap['bu'])
            dec.bstem_vhist.copy_(snap['bv'])
        if self.has_sconv:
            for dst, src in zip(dec.sconv_hist, snap['sconv']):
                dst.copy_(src)
        if self.has_hconv:
            for dst, src in zip(dec.hmem_yhist, snap['yhist']):
                dst.copy_(src)
        for dst, src in zip(dec.hmem_M, snap['M']):
            dst.copy_(src)
        for dst, src in zip(dec.hmem_kprev, snap['kp']):
            dst.copy_(src)
        if self.sheaf_seq:
            for dst, src in zip(dec.sheaf_prev_prefix, snap['pp']):
                dst.copy_(src)

    def _ensure_graph(self, key):
        g = self._graphs.get(key)
        if g is not None:
            return g
        c, has_high = key
        snap = self._snapshot_state()
        cs = self._capture_stream
        torch.cuda.synchronize(self.dev)
        cs.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(cs):
            for _ in range(3):
                self._run_step_static(c, has_high)
        torch.cuda.synchronize(self.dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=cs):
            self._run_step_static(c, has_high)
        torch.cuda.synchronize(self.dev)
        self._restore_state(snap)
        self._graphs[key] = g
        return g

    @torch.no_grad()
    def append(self, token_id):
        self._sync_from_decoder()
        n = self.dec.t + 1
        c = ((n & -n).bit_length() - 1) if self.tree_on else 0
        high = (n & (n - 1)) if self.tree_on else 0
        has_high = bool(high)
        p_hi = ((high & -high).bit_length() - 1) if has_high else 0

        if self.cache_fold or self.use_cuda_graph:
            self._step_meta_cpu[0] = int(token_id)
            self._step_meta_cpu[1] = int(p_hi)
            self._step_meta_gpu.copy_(self._step_meta_cpu, non_blocking=self.is_cuda)
            if self.use_cuda_graph:
                key = (c, has_high) if self.tree_on else (0, False)
                g = self._ensure_graph(key)
                g.replay()
            else:
                self._run_step_static(c, has_high)
            out = self._logits_buf.clone()
        else:
            out = self._run_step_eager_nofold(int(token_id), n, c)

        self._sync_views_to_decoder(n)
        return out


class OperaDecoder:
    """Incremental decoder for OperaSpinorFenwickTree (fold_mode='left').

    Usage:
        dec = OperaDecoder(model)
        for tid in prompt_ids:
            logits = dec.append(tid)      # logits for the NEXT token
        # sample from logits, then dec.append(sampled) and repeat

    `append` returns the final-layer logits [vocab_size] at the position
    just appended (i.e. the distribution over the token that follows).

    Optional keyword args:
        fast        enable pre-packed single-row engine on supported v11/v10tok/
                    gdnotree models (default True; exact fallback otherwise).
        cache_fold  cache reusable left-nested Fenwick prefix folds so each step
                    runs <= 1 fold compose per layer instead of popcount(t)
                    (adds popcount(t)-1 vectors/layer, counted in state_numel).
        cuda_graph  capture & replay per-carry-depth CUDA Graphs keyed on
                    (ctz(t+1), has_high) on CUDA devices (auto-enables fast and
                    cache_fold; safely ignored on CPU/MPS).
    """

    def __init__(self, model, device=None, *, fast=True, cache_fold=False, cuda_graph=False):
        if model.fold_mode != 'left':
            raise NotImplementedError(
                f"OperaDecoder supports fold_mode='left' only "
                f"(got {model.fold_mode!r})")
        # readout_mode='multistate' and mem_mode='delta' ARE supported:
        # the multistate reduction is a static function of the fold's
        # blocks, and the delta memory is incremental by design (M_t
        # updates rank-one per token). Same ops, same order as the
        # batched path -> exactness asserted in opera_lm.selftest.
        if model.rot_free_fold is not None:
            # The batched prefix_states switches fold rotations only on
            # quat_fold (model.py:1022); the free+separate-rotors case is
            # ambiguous upstream, so refuse rather than diverge.
            raise NotImplementedError(
                "fold_rotors='separate' with rot_mode='free' is not "
                "supported by OperaDecoder")
        if model.use_metal:
            raise NotImplementedError(
                "OperaDecoder runs the eager compose path only; "
                "set use_metal=False for inference")
        if getattr(model, 'fold_grade', None) is not None:
            # The graded fold masks each step's accumulator write per
            # slot group; this decoder folds unmasked and would silently
            # decode a different function.
            raise NotImplementedError(
                "fold_grade (scale-graded readout) is not supported by "
                "OperaDecoder yet")
        if (getattr(model, 'frame_gain', None) is not None
                or getattr(model, 'hmem_chain', False)):
            # experimental training-only options: this decoder does not
            # implement them and would silently decode a different function
            raise NotImplementedError(
                "frame_mode / hmem_chain are not supported by OperaDecoder")
        self.model = model
        self.device = (device if device is not None
                       else next(model.parameters()).device)
        model.eval()
        if getattr(model, 'tree_mode', 'on') == 'off':
            self.rots = [None] * model.num_layers
            self.fold_rots = self.rots
        else:
            # Rotations are deterministic functions of the parameters;
            # resolve them once per layer (tree and fold) instead of per node.
            self.rots = [model.get_rotations(l) for l in range(model.num_layers)]
            if model.quat_fold is not None:
                # Mirror model.py:1022 exactly (fold rotors only via quat_fold).
                self.fold_rots = [model.get_rotations(l, fold=True)
                                  for l in range(model.num_layers)]
            else:
                self.fold_rots = self.rots
        self._fast = None
        self.fold_cache = None
        self.use_cuda_graph = bool(cuda_graph) and (self.device.type == 'cuda')
        self.cache_fold = bool(cache_fold) or (
            self.use_cuda_graph and getattr(model, 'tree_mode', 'on') != 'off')
        self._want_fast = bool(fast) or self.use_cuda_graph or self.cache_fold
        self.reset()
        if self._want_fast and _can_use_fast_engine(model):
            self._fast = _FastStepEngine(
                self, cache_fold=self.cache_fold, cuda_graph=self.use_cuda_graph)
            self.fold_cache = [[] for _ in range(model.num_layers)] if self.cache_fold else None
        else:
            self.cache_fold = False
            self.use_cuda_graph = False

    def reset(self):
        """Drop all cached state (new conversation / context truncation)."""
        self.t = 0
        self.chunk_pos = 0
        # The Fenwick frontier, not the whole tree. A node is read twice
        # after it is built: as the left child of its parent (when its
        # sibling arrives) and as a fold block of the prefixes in between.
        # Both uses end when its parent is composed, and the fold blocks
        # of prefix n are exactly the unpaired nodes (one per set bit of
        # n). So per layer and level we keep:
        #   pend[layer][level]  the unpaired node, or None
        #   count[layer][level] nodes built so far at that level
        # -> state is <= log2(T) + 1 node vectors per layer instead of
        # ~2T, and append never copies a growing tensor.
        L = self.model.num_layers
        self.pend = [[] for _ in range(L)]
        self.count = [[] for _ in range(L)]
        # tree_disent_rank: the RAW (pre-disentangle) left neighbour of
        # the next node at each level feeds its disentangler update.
        self.last_raw = [[] for _ in range(L)]
        # hmem: per-layer running memory M [n, 4] (fp32) and the previous
        # position's unit key (zeros before the first token: no binding).
        if getattr(self.model, 'hmem_nb', 0):
            n = self.model.hmem_nb
            rule = getattr(self.model, 'hmem_rule', 'hebbian')
            if rule in ('gdelta', 'gdelta_qkv'):
                P = self.model.hmem_delta_p
                self.hmem_M = [torch.zeros(n, P, P, device=self.device)
                               for _ in range(self.model.num_layers)]
                self.hmem_kprev = [torch.zeros(n, P, device=self.device)
                                   for _ in range(self.model.num_layers)]
            else:
                self.hmem_M = [torch.zeros(n, 4, device=self.device)
                               for _ in range(self.model.num_layers)]
                self.hmem_kprev = [torch.zeros(n, 4, device=self.device)
                                   for _ in range(self.model.num_layers)]
            # hmem_conv: the last K raw projections (row 0 = newest)
            self.hmem_yhist = ([None] * self.model.num_layers
                               if getattr(self.model, 'hmem_conv', 0) else None)
            self.hmem_M_chunk = ([torch.zeros(n, 4, device=self.device)
                                  for _ in range(self.model.num_layers)]
                                 if rule in ('yaad_l2', 'yaad_huber')
                                 else None)
        else:
            self.hmem_M = self.hmem_kprev = None
            self.hmem_M_chunk = None
        # stream_conv / ffn_conv: the last K inputs per layer (row 0 = newest)
        self.sconv_hist = ([None] * L
                           if getattr(self.model, 'stream_conv_w', None) is not None
                           else None)
        self.fconv_hist = ([None] * L
                           if getattr(self.model, 'ffn_conv_w', None) is not None
                           else None)
        # ctx_trace: per layer the running numerators [K, d] (fp32) and the
        # shared running denominators [K]
        if getattr(self.model, 'ctx_trace_g', None) is not None:
            K = len(self.model.ctx_trace)
            self.ctx_num = [None] * L
            self.ctx_den = [torch.zeros(K, dtype=torch.float64) for _ in range(L)]
        else:
            self.ctx_num = self.ctx_den = None
        # T1.4: per-layer delta-rule memory state M (fp32, as in the
        # batched path). None when the arm is off.
        if getattr(self.model, 'mem_mode', 'none') == 'delta':
            dm = self.model.mem_dim
            self.mem = [torch.zeros(dm, dm, dtype=torch.float32,
                                    device=self.device)
                        for _ in range(self.model.num_layers)]
        else:
            self.mem = None
        if getattr(self.model, 'chunk_mode', 'none') != 'none':
            if getattr(self.model, 'codec_layers', 1) > 1:
                self._b_enc_st = [{} for _ in range(self.model.codec_layers)]
                self._b_dec_st = [{} for _ in range(self.model.codec_layers)]
            else:
                self._b_enc_st = {}
                self._b_dec_st = {}
            self._prev_rk = None
            self._z_bar = torch.zeros(self.model.d_model, device=self.device)
        else:
            self._b_enc_st = self._b_dec_st = self._prev_rk = self._z_bar = None
        self.sheaf_prev_prefix = (
            [torch.zeros(self.model.d_model, device=self.device) for _ in range(L)]
            if getattr(self.model, 'block_mode', 'coupled') == 'sheaf_seq' else None)
        self.bstem_uhist = None
        self.bstem_vhist = None
        self.fold_cache = (
            [[] for _ in range(L)]
            if getattr(self, 'cache_fold', False) else None)
        if getattr(self, '_fast', None) is not None:
            self._fast.reset()

    def _embed_position(self, token_id, t, geom=None, geom_block=0):
        """Embedding + positional contribution for position t (eval: no
        dropout). Matches model.forward's embedding stage for one row.

        geom (optional [3] tensor): mirrors forward()'s geom/geom_mask --
        non-LM callers only, splices a literal vector into block
        `geom_block` of this ONE leaf, after PE, before it enters the
        tree. A single append() call is always "this position or not",
        so unlike forward() there's no separate mask arg: geom is not
        None means inject here, with an all-True (scalar) mask."""
        m = self.model
        tok = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
        x = m.word_emb(tok)[0, 0]                          # [d_model]
        if m.pe_mode == 'sin':
            x = x + sinusoidal_pos_enc(t + 1, m.d_model, self.device)[t]
        elif m.pe_mode == 'rotor':
            cos, sin = rotor_pos_tables(t + 1, m.nb_model, self.device)
            x = apply_rotor_pe(x.reshape(1, 1, -1),
                               cos[t:], sin[t:], m.nb_model)[0, 0]
        if geom is not None:
            mask = torch.ones((), dtype=torch.bool, device=self.device)
            x = inject_geometry(x, geom, mask, m.nb_model, geom_block)
        if getattr(m, 'byte_stem_dim', 0) > 0:
            es = m.byte_stem_norm(x.unsqueeze(0))[0]
            u_s, v_s = m.byte_stem_in(es).chunk(2, dim=-1)
            wu = m.byte_stem_conv_u.float()
            Ku = wu.shape[1]
            hu = self.bstem_uhist
            if hu is None:
                hu = u_s.new_zeros(Ku, u_s.shape[-1], dtype=torch.float32)
            hu = torch.cat([u_s.float().unsqueeze(0), hu[:Ku - 1]], 0)
            self.bstem_uhist = hu
            u_c = (u_s.float() + (hu * wu.t()).sum(0)).to(u_s.dtype)

            wv = m.byte_stem_conv_v.float()
            Kv = wv.shape[1]
            hv = self.bstem_vhist
            if hv is None:
                hv = v_s.new_zeros(Kv, v_s.shape[-1], dtype=torch.float32)
            hv = torch.cat([v_s.float().unsqueeze(0), hv[:Kv - 1]], 0)
            self.bstem_vhist = hv
            v_c = (v_s.float() + (hv * wv.t()).sum(0)).to(v_s.dtype)

            x = x + m.peri_stem_norm(m.byte_stem_out(F.silu(u_c) * v_c).unsqueeze(0))[0]
        return x

    def _fold_twist(self, blk, level, layer_idx):
        """--fold-scale: a block of span 2^k enters the fold twisted by
        angle k*theta_b about its z-axis (model.py:1036-1049), one row."""
        m = self.model
        theta = m.fold_theta[layer_idx]                            # [nb]
        ang = level * theta
        c, s = torch.cos(ang), torch.sin(ang)
        h = blk.reshape(m.nb, 4)
        sc, vx, vy, vz = h[:, 0], h[:, 1], h[:, 2], h[:, 3]
        vx2 = vx * c - vy * s
        vy2 = vx * s + vy * c
        return torch.stack([sc, vx2, vy2, vz], dim=-1).reshape(m.d)

    def _step_backbone_vec(self, x):
        m = self.model
        t = self.chunk_pos
        d = m.d                        # tree width
        head_in = None
        stream_hist = [x] if getattr(m, 'dense_stream', False) else None
        prev_new_nodes = None
        lat_v0 = None
        lat_prev_r = None
        for l in range(m.num_layers):
            pend, count, last_raw = self.pend[l], self.count[l], self.last_raw[l]
            if stream_hist is not None and l > 0:
                raw_ds = m.dense_alpha[l - 1].float()
                w_ds = (torch.softmax(raw_ds, dim=0)
                        if getattr(m, 'dense_stream', False) == 'convex'
                        else raw_ds).to(x.dtype)
                x = sum(w_ds[j] * stream_hist[j] for j in range(l + 1))

            # stream_conv: causal depthwise conv on the layer's stream
            # input, x_t + sum_j w[:, j] * x_{t-j} (fp32 inside) -- one row
            # of hmem_kernel.causal_dwconv_reference.
            if self.sconv_hist is not None:
                w = m.stream_conv_w[l].float()                    # [d, K]
                K = w.shape[1]
                h = self.sconv_hist[l]
                if h is None:
                    h = x.new_zeros(K, x.shape[-1], dtype=torch.float32)
                h = torch.cat([x.float().unsqueeze(0), h[:K - 1]], 0)
                self.sconv_hist[l] = h
                x = (x.float() + (h * w.t()).sum(0)).to(x.dtype)

            # The layer's leaf: the stream, pre-normed (resid_mode='add')
            # and lifted to tree width (state_mult) -- as in forward().
            leaf = x
            if m.tree_in_norm is not None:
                leaf = m.tree_in_norm[l](leaf)
            if m.tree_in is not None:
                leaf = m.tree_in[l](leaf)

            if getattr(m, 'tree_mode', 'on') == 'off':
                prefix = leaf
                new_nodes = {}
            else:
                R_L, R_R, R_O = self.rots[l]
                # Insert the new leaf and build its (new) ancestor nodes.
                # Node (k, j) is composed the moment its span completes and
                # never changes afterwards; once composed into its parent it
                # is dropped (see reset()).
                ins = leaf
                k = 0
                new_nodes = {}
                while True:
                    if len(count) <= k:
                        pend.append(None)
                        count.append(0)
                        last_raw.append(None)
                    n = count[k]
                    raw = ins
                    if m.tree_disent_up is not None:
                        # causal disentangler from the RAW left neighbour, as
                        # in build_tree (node 0 of a level has none)
                        if n >= 1:
                            ins = ins + m._lowrank_corr(last_raw[k],
                                                        'tree_disent', l)
                        last_raw[k] = raw
                    if (getattr(m, 'tree_lattice', False) and l > 0
                            and prev_new_nodes is not None and k >= 1
                            and k in prev_new_nodes):
                        p_lv = prev_new_nodes[k].reshape(m.nb, 4).float()
                        p_norm = p_lv * p_lv.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
                        g_lv = m.tree_lat_gate[l - 1][min(k - 1, 15)].float()
                        ins = (ins.float().reshape(m.nb, 4)
                               + g_lv[:, None] * p_norm).reshape(d).to(leaf.dtype)
                    new_nodes[k] = ins
                    count[k] = n + 1
                    if n % 2 == 1:
                        left = pend[k].unsqueeze(0)
                        pend[k] = None
                        ins = m._compose(left, ins.unsqueeze(0),
                                         l, R_L, R_R, R_O)[0][0]
                        k += 1
                    else:
                        pend[k] = ins
                        break

                # Fold the Fenwick blocks of prefix length t+1, largest block
                # first, with the fold's own rotations/bias -- the same op
                # sequence as the batched left fold for this one position.
                # Those blocks are exactly the unpaired nodes, one per set bit
                # of t+1 (fenwick_blocks_of(t+1) lists the same (level, j)).
                fR_L, fR_R, fR_O = self.fold_rots[l]
                fgb = (m.fold_gate_bias[l]
                       if m.fold_gate_bias is not None else None)
                # fold_h0: start from the learned accumulator and compose
                # every block (the batched fold's step 0), else seed with
                # the first block.
                acc = (m.fold_h0[l].to(leaf.dtype) if m.fold_h0 is not None
                       else None)
                blocks = []            # (level, block state) for the readout
                for lvl in reversed(range(len(pend))):
                    blk = pend[lvl]
                    if blk is None:
                        continue
                    if m.fold_theta is not None:
                        blk = self._fold_twist(blk, lvl, l)
                    blocks.append((lvl, blk))
                    if acc is None:
                        acc = blk
                    else:
                        acc = m._compose(
                            m._fold_innov(acc, blk, l).unsqueeze(0),
                            blk.unsqueeze(0), l, fR_L, fR_R, fR_O,
                            gate_bias=fgb, fold=True)[0][0]
                prefix = acc
                # fold_dir='both': counterclockwise (right-nested) fold over the
                # same blocks, older block as the LEFT child, joined by the
                # per-slot gain -- same ops/order as model._right_fold.
                if getattr(m, 'fold_join_gain', None) is not None:
                    acc_r = blocks[-1][1]
                    for (_lv, blk) in reversed(blocks[:-1]):
                        acc_r = m._compose(blk.unsqueeze(0), acc_r.unsqueeze(0),
                                           l, fR_L, fR_R, fR_O, fold=True)[0][0]
                    g = m.fold_join_gain[l].to(acc.dtype)
                    prefix = (prefix.reshape(m.nb, 4)
                              + g[:, None] * acc_r.reshape(m.nb, 4)).reshape(d)

                # T0.4: static multi-state reduction over the same blocks
                # (batched path reads the post-twist `gathered`; so do we).
                if getattr(m, 'readout_mode', 'none') == 'multistate':
                    red = None
                    for s, (lvl, blk) in enumerate(blocks):
                        le = level_sin_enc(
                            torch.tensor([[lvl]], device=self.device),
                            m.d)[0, 0].to(blk.dtype)
                        term = m.readout_gate[l, s] * (blk + le)
                        red = term if red is None else red + term
                    prefix = prefix + m.readout_out[l](red)

                if getattr(m, 'fenwick_attn_heads', 0) > 0:
                    H_fa = m.fenwick_attn_heads
                    dh = d // H_fa
                    lv_t = torch.tensor([[lv for lv, _ in blocks]], device=self.device)
                    blks = torch.stack([b for _, b in blocks], dim=0)
                    g_lvl = blks + level_sin_enc(lv_t, d)[0].to(blks.dtype)
                    q_fa = m.fa_q_norm[l](m.fa_q[l](leaf).reshape(H_fa, dh))
                    kv_fa = m.fa_kv[l](g_lvl).reshape(len(blocks), 2, H_fa, dh)
                    k_fa = m.fa_k_norm[l](kv_fa[:, 0])
                    v_fa = kv_fa[:, 1]
                    sc_fa = torch.einsum('hd,shd->hs', q_fa.float(), k_fa.float()) * (dh ** -0.5)
                    w_fa = torch.softmax(sc_fa, dim=-1).to(v_fa.dtype)
                    ctx_fa = torch.einsum('hs,shd->hd', w_fa, v_fa).reshape(d)
                    prefix = prefix + (m.fa_gain[l] * m.fa_out[l](ctx_fa)).to(prefix.dtype)
                if getattr(m, 'fenwick_loglin', False):
                    lam_all = F.softplus(m.fll_level_gate[l](leaf).float())
                    lv_idx = torch.tensor([min(lv, 15) for lv, _ in blocks],
                                          device=self.device, dtype=torch.long)
                    blks = torch.stack([b.float() for _, b in blocks], dim=0)
                    w_ll = lam_all[lv_idx]
                    w_ll = w_ll / w_ll.sum().clamp_min(1e-6)
                    ctx_ll = (w_ll[:, None] * blks).sum(dim=0).to(prefix.dtype)
                    prefix = prefix + m.fll_out_gain[l].to(prefix.dtype) * ctx_ll

                # T1.4: rank-one delta-rule update of this layer's memory
                # from the new leaf, then content query from the prefix.
                if self.mem is not None:
                    k = F.normalize(m.mem_k[l](leaf), dim=-1).float()
                    v = m.mem_v[l](leaf).float()
                    beta = torch.sigmoid(m.mem_beta[l](leaf)).float()
                    M = self.mem[l]
                    M += beta * ((v - M @ k).unsqueeze(-1) @ k.unsqueeze(0))
                    q = m.mem_q[l](prefix).float()
                    y = (M @ q).to(prefix.dtype)
                    g = torch.sigmoid(m.mem_gate[l](
                        torch.cat([prefix, y], dim=-1)))
                    prefix = prefix + g * m.mem_out[l](y)

            if getattr(m, 'tree_lattice', False):
                prev_new_nodes = new_nodes
            if m.tree_out is not None:
                prefix = m.tree_out[l](prefix)

            if getattr(m, 'block_mode', 'coupled') == 'sheaf_seq':
                prev_p = self.sheaf_prev_prefix[l].to(prefix.dtype)
                self.sheaf_prev_prefix[l] = prefix.detach()
                if getattr(m, 'peri_cob_norm', None) is not None:
                    frame_u = (m.peri_tree_norm[l](m.mix_out[l](prefix))
                               + m.peri_cob_norm[l](m.sheaf_cob[l](leaf - prev_p)))
                else:
                    frame_u = m.peri_tree_norm[l](
                        m.mix_out[l](prefix) + m.sheaf_cob[l](leaf - prev_p))
                x = x + frame_u
                x_hmem = m.hmem_frame_norm[l](x)
            else:
                x_hmem = leaf if getattr(m, 'hmem_in_norm', False) else x
                if getattr(m, 'hmem_tree_cond', False):
                    x_hmem = x_hmem + (
                        m.hmem_tree_gate[l].to(x_hmem.dtype) * m.hmem_tree_norm[l](prefix))
            mem_out = None
            if self.hmem_M is not None:
                from .model import quat_mul, quat_conj, quat_mul_conj_a
                if getattr(m, 'hmem_cms', None) is not None:
                    Wk_all = m.hmem_k[l].weight
                    Wv_all = m.hmem_v[l].weight
                    Lf_all = (m.hmem_decay_logit[l]
                              if m.hmem_decay_logit is not None else None)
                    Wf_all = (m.hmem_forget_gate[l].weight
                              if m.hmem_forget_gate is not None else None)
                    r_banks = []
                    s0 = 0
                    for m_idx, (lvl, ns) in enumerate(m.hmem_cms):
                        s1 = s0 + ns
                        Wk = Wk_all[4 * s0:4 * s1]
                        Wv = Wv_all[4 * s0:4 * s1]
                        wg = (m.hmem_write_gate[l] if m_idx == 0
                              else m.hmem_cms_write_gate[l][m_idx - 1])
                        Lf = Lf_all[s0:s1] if Lf_all is not None else None
                        Wf = Wf_all[s0:s1] if Wf_all is not None else None
                        if lvl == 0:
                            Ws = [Wk, Wv, wg.weight]
                            bs = [Wk.new_zeros(8 * ns), wg.bias]
                            y0 = F.linear(x_hmem, torch.cat(Ws, 0), torch.cat(bs, 0)).float()
                            k = m._hmem_keynorm(y0[:4 * ns].reshape(ns, 4))
                            v = y0[4 * ns:8 * ns].reshape(ns, 4)
                            w = torch.sigmoid(y0[8 * ns:])
                            upd = quat_mul(self.hmem_kprev[l][s0:s1], v) * w.unsqueeze(-1)
                            if m.hmem_decay != 'none':
                                z = Lf.float()
                                if Wf is not None:
                                    z = z + F.linear(x_hmem, Wf).float()
                                lam = torch.sigmoid(z).unsqueeze(-1)
                                M_m = lam * self.hmem_M[l][s0:s1] + upd
                            else:
                                M_m = self.hmem_M[l][s0:s1] + upd
                            self.hmem_M[l][s0:s1] = M_m
                            self.hmem_kprev[l][s0:s1] = k
                            r_m = quat_mul_conj_a(k, M_m)
                        else:
                            if lvl in new_nodes:
                                u = new_nodes[lvl]
                                Ws = [Wk, Wv, wg.weight]
                                bs = [Wk.new_zeros(8 * ns), wg.bias]
                                ym = F.linear(u, torch.cat(Ws, 0), torch.cat(bs, 0)).float()
                                kw = m._hmem_keynorm(ym[:4 * ns].reshape(ns, 4))
                                vm = ym[4 * ns:8 * ns].reshape(ns, 4)
                                wm = torch.sigmoid(ym[8 * ns:])
                                upd = quat_mul(self.hmem_kprev[l][s0:s1], vm) * wm.unsqueeze(-1)
                                if m.hmem_decay != 'none':
                                    z = Lf.float()
                                    if Wf is not None:
                                        z = z + F.linear(u, Wf).float()
                                    lam = torch.sigmoid(z).unsqueeze(-1)
                                    self.hmem_M[l][s0:s1] = lam * self.hmem_M[l][s0:s1] + upd
                                else:
                                    self.hmem_M[l][s0:s1] = self.hmem_M[l][s0:s1] + upd
                                self.hmem_kprev[l][s0:s1] = kw
                            q = m._hmem_keynorm(
                                F.linear(prefix, Wk).float().reshape(ns, 4))
                            r_m = quat_mul_conj_a(q, self.hmem_M[l][s0:s1])
                        rn = m.hmem_norm[l][m_idx](r_m.reshape(4 * ns))
                        if getattr(m, '_hmem_cms_zero_slow', False) and lvl > 0:
                            rn = torch.zeros_like(rn)
                        r_banks.append(rn)
                        s0 = s1
                    r_cat = torch.cat(r_banks, dim=-1)
                    if getattr(m, 'hmem_og', None) is not None:
                        r_cat = r_cat * F.silu(m.hmem_og[l](x_hmem).float())
                    mem_out = (
                        m.hmem_gain[l] * m.hmem_o[l](r_cat.to(prefix.dtype))
                    ).to(prefix.dtype)
                elif getattr(m, 'hmem_rule', 'hebbian') == 'gdelta_qkv':
                    H, P = m.hmem_nb, m.hmem_delta_p
                    D = H * P
                    xk = (prefix if getattr(m, 'hmem_key_src', 'current') == 'prefix'
                          else x_hmem)
                    qr = m.hmem_q[l](x_hmem)
                    kr = m.hmem_k[l](xk)
                    vr = m.hmem_v[l](x_hmem)
                    if getattr(m, 'hmem_conv', 0):
                        y = torch.cat([qr, kr, vr], dim=-1)
                        K = m.hmem_conv
                        h = self.hmem_yhist[l]
                        if h is None:
                            h = y.new_zeros(K, y.shape[-1])
                        h = torch.cat([y.unsqueeze(0), h[:K - 1]], 0)
                        self.hmem_yhist[l] = h
                        yc = m._hmem_conv_row(h, l)
                        qr, kr, vr = yc[:D], yc[D:2 * D], yc[2 * D:]
                    q = F.normalize(F.silu(qr.float()).reshape(H, P), dim=-1)
                    k = F.normalize(F.silu(kr.float()).reshape(H, P), dim=-1)
                    v = vr.float().reshape(H, P)
                    if getattr(m, 'hmem_v0_lerp', False):
                        if l == 0:
                            lat_v0 = v
                        else:
                            g_v0 = torch.sigmoid(m.hmem_v0_gate_up[l - 1](
                                m.hmem_v0_gate_down[l - 1](x_hmem)).float())
                            v = v + g_v0[:, None] * (lat_v0 - v)
                    if getattr(m, 'hmem_decay', 'none') != 'none':
                        a = m._hmem_lambda(x_hmem, l).float()
                        if getattr(m, 'hmem_kda_decay', False):
                            a = a.reshape(H, P)
                    else:
                        a = k.new_ones(H)
                    bt = (m.hmem_delta_beta_max
                          * torch.sigmoid(m.hmem_beta_gate[l](x_hmem).float()))
                    S_dec = (a[:, None, :] if a.dim() == 2 else a[:, None, None]) * self.hmem_M[l]
                    v_hat = torch.einsum('hij,hj->hi', S_dec, k)
                    S = S_dec + (bt[:, None] * (v - v_hat)).unsqueeze(-1) * k.unsqueeze(-2)
                    self.hmem_M[l] = S
                    r = torch.einsum('hij,hj->hi', S, q)
                    mem_out = m._hmem_out(r, l, prefix.dtype, x_gate=x_hmem)
                elif getattr(m, 'hmem_rule', 'hebbian') == 'gdelta':
                    H, P = m.hmem_nb, m.hmem_delta_p
                    D = H * P
                    xk = (prefix if getattr(m, 'hmem_key_src', 'current') == 'prefix'
                          else x_hmem)
                    kr = m.hmem_k[l](xk)
                    vr = m.hmem_v[l](x_hmem)
                    if getattr(m, 'hmem_conv', 0):
                        y = torch.cat([kr, vr], dim=-1)
                        K = m.hmem_conv
                        h = self.hmem_yhist[l]
                        if h is None:
                            h = y.new_zeros(K, y.shape[-1])
                        h = torch.cat([y.unsqueeze(0), h[:K - 1]], 0)
                        self.hmem_yhist[l] = h
                        yc = m._hmem_conv_row(h, l)
                        kr, vr = yc[:D], yc[D:]
                    kr_f = kr.float().reshape(H, P)
                    v = vr.float().reshape(H, P)
                    if getattr(m, 'hmem_lattice', False) is True and l > 0:
                        rp_n = lat_prev_r * lat_prev_r.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
                        rk_d = torch.einsum('hp,hpq->hq', rp_n,
                                            m.hmem_lat_wrk[l - 1].float())
                        kr_f = kr_f + m.hmem_lat_rk_gate[l - 1].float()[:, None] * rk_d
                        v = v + m.hmem_lat_v0_gate[l - 1].float()[:, None] * lat_v0
                    if getattr(m, 'hmem_v0_lerp', False):
                        if l == 0:
                            lat_v0 = v
                        else:
                            g_v0 = torch.sigmoid(m.hmem_v0_gate_up[l - 1](
                                m.hmem_v0_gate_down[l - 1](x_hmem)).float())
                            v = v + g_v0[:, None] * (lat_v0 - v)
                    k = F.normalize(kr_f, dim=-1)
                    if getattr(m, 'hmem_decay', 'none') != 'none':
                        a = m._hmem_lambda(x_hmem, l).float()
                        if getattr(m, 'hmem_kda_decay', False):
                            a = a.reshape(H, P)
                    else:
                        a = k.new_ones(H)
                    bt = (m.hmem_delta_beta_max
                          * torch.sigmoid(m.hmem_beta_gate[l](x_hmem).float()))
                    S_dec = (a[:, None, :] if a.dim() == 2 else a[:, None, None]) * self.hmem_M[l]
                    v_hat = torch.einsum('hij,hj->hi', S_dec, self.hmem_kprev[l])
                    S = (S_dec
                         + (bt[:, None] * (v - v_hat)).unsqueeze(-1)
                         * self.hmem_kprev[l].unsqueeze(-2))
                    self.hmem_M[l] = S
                    self.hmem_kprev[l] = k
                    if getattr(m, 'hmem_q_proj', None) is not None:
                        qd = m.hmem_q_proj[l](x_hmem).float().reshape(H, P)
                        qr = kr_f + m.hmem_q_gain[l].float()[..., None] * qd
                        q = F.normalize(qr, dim=-1)
                    elif getattr(m, 'hmem_q_head', None) is not None:
                        qd = torch.einsum('hp,hpq->hq', kr_f, m.hmem_q_head[l].float())
                        qr = kr_f + m.hmem_q_gain[l].float()[..., None] * qd
                        q = F.normalize(qr, dim=-1)
                    else:
                        q = k
                    r = torch.einsum('hij,hj->hi', S, q)
                    if getattr(m, 'hmem_lattice', False):
                        if l == 0 and m.hmem_lattice is True:
                            lat_v0 = v
                        elif l > 0:
                            q_hop = F.normalize(
                                torch.einsum('hp,hpq->hq', kr_f,
                                             m.hmem_lat_uhop[l - 1].float()),
                                dim=-1)
                            r_hop = torch.einsum('hij,hj->hi', self.hmem_M[0], q_hop)
                            r = r + m.hmem_lat_hop_gate[l - 1].float()[:, None] * r_hop
                        if m.hmem_lattice is True:
                            lat_prev_r = r
                    mem_out = m._hmem_out(r, l, prefix.dtype, x_gate=x_hmem)
                elif getattr(m, 'hmem_rule', 'hebbian') in ('yaad_l2', 'yaad_huber'):
                    if t % m.hmem_chunk == 0:
                        self.hmem_M_chunk[l] = self.hmem_M[l].clone()
                    n = m.hmem_nb
                    D = 4 * n
                    k, v, w = m._hmem_parts(x_hmem, l)
                    lam = (m._hmem_lambda(x_hmem, l).unsqueeze(-1)
                           if getattr(m, 'hmem_decay', 'none') != 'none' else None)
                    if t < m.hmem_chunk:
                        v_hat = torch.zeros_like(v)
                    else:
                        u = quat_mul_conj_a(self.hmem_kprev[l], self.hmem_M_chunk[l])
                        norm_mod = m.hmem_pred_norm[l]
                        u_norm = F.rms_norm(u.reshape(D), (D,),
                                            norm_mod.weight.float(), norm_mod.eps)
                        W_hollow = m.hmem_pred[l].weight.float() * m._hmem_hollow_mask
                        v_hat = (m.hmem_pred_alpha[l].float()
                                 * F.linear(u_norm, W_hollow)).reshape(n, 4)
                    e = v - v_hat
                    if m.hmem_rule == 'yaad_huber':
                        kap = F.softplus(m.hmem_huber_gate[l](x_hmem).float())  # [1]
                        e_rms = (e.pow(2).sum(dim=-1).mean() + 1e-6).sqrt()
                        e_tilde = e * torch.rsqrt(1.0 + (kap * e_rms).pow(2))
                    else:
                        e_tilde = e
                    upd = quat_mul(self.hmem_kprev[l], e_tilde) * w.unsqueeze(-1)
                    if lam is not None:
                        self.hmem_M[l] = lam * self.hmem_M[l] + upd
                    else:
                        self.hmem_M[l] = self.hmem_M[l] + upd
                    r = quat_mul_conj_a(k, self.hmem_M[l])
                    mem_out = m._hmem_out(r, l, prefix.dtype, x_gate=x_hmem)
                    self.hmem_kprev[l] = k
                else:
                    x_key = (prefix if getattr(m, 'hmem_key_src', 'current') == 'prefix'
                             else None)
                    if self.hmem_yhist is not None:
                        # short conv: convolve the newest raw projection with
                        # the K-1 before it, then the same parts as the kernel
                        y = m._hmem_proj(x_hmem, l, conv=False, x_key=x_key)
                        K = m.hmem_conv
                        h = self.hmem_yhist[l]
                        if h is None:
                            h = y.new_zeros(K, y.shape[-1])
                        h = torch.cat([y.unsqueeze(0), h[:K - 1]], 0)
                        self.hmem_yhist[l] = h
                        yc = m._hmem_conv_row(h, l).float()
                        n = m.hmem_nb
                        k = m._hmem_keynorm(yc[:4 * n].reshape(n, 4))
                        q = k
                        v = yc[4 * n:8 * n].reshape(n, 4)
                        w = torch.sigmoid(yc[8 * n:8 * n + 1])
                        if m.hmem_decay == 'gated':
                            lam = torch.sigmoid(yc[8 * n + 1:] + m.hmem_decay_logit[l].float())
                        elif m.hmem_decay == 'fixed':
                            lam = torch.sigmoid(m.hmem_decay_logit[l].float())
                        else:
                            lam = torch.ones(n, device=yc.device)
                        lam = lam.unsqueeze(-1)
                    else:
                        k, v, w = m._hmem_parts(x_hmem, l, x_key=x_key)
                        if getattr(m, 'hmem_q_delta', None) is not None:
                            n = m.hmem_nb
                            kr = m.hmem_k[l](x_hmem if x_key is None else x_key).float()
                            qr = kr + m.hmem_q_delta[l](x_hmem).float()
                            q = m._hmem_keynorm(qr.reshape(n, 4))
                        else:
                            q = k
                        lam = (m._hmem_lambda(x_hmem, l).unsqueeze(-1)     # [n, 1]
                               if getattr(m, 'hmem_decay', 'none') != 'none' else None)
                    upd = quat_mul(self.hmem_kprev[l], v) * w
                    if lam is not None:
                        self.hmem_M[l] = lam * self.hmem_M[l] + upd
                    else:
                        self.hmem_M[l] = self.hmem_M[l] + upd
                    r = quat_mul_conj_a(q, self.hmem_M[l])
                    mem_out = m._hmem_out(r, l, prefix.dtype, x_gate=x_hmem)
                    self.hmem_kprev[l] = k
            if mem_out is not None and getattr(m, 'block_mode', 'coupled') not in ('clean_split', 'sheaf_seq'):
                prefix = prefix + mem_out

            # ctx_trace: running means of the layer's stream input at the
            # fixed half-lives, one row of model._ctx_trace.
            if self.ctx_num is not None:
                a = torch.tensor([2.0 ** (-1.0 / h) for h in m.ctx_trace],
                                 dtype=torch.float64)
                xf = x.float()
                num = self.ctx_num[l]
                af = a.float().to(xf.device).unsqueeze(1)             # [K, 1]
                num = (xf.unsqueeze(0).expand(len(a), -1).clone() if num is None
                       else af * num + xf.unsqueeze(0))
                den = a * self.ctx_den[l] + 1.0
                self.ctx_num[l], self.ctx_den[l] = num, den
                mean = num / den.float().to(xf.device).unsqueeze(1)   # [K, d]
                prefix = prefix + (mean * m.ctx_trace_g[l].float().t()).sum(0).to(prefix.dtype)

            # Position-wise cross-layer mixing, as in forward().
            if getattr(m, 'block_mode', 'coupled') in ('split', 'clean_split'):
                mix = m.mix_out[l](prefix)
                if getattr(m, 'block_mode', 'coupled') == 'clean_split':
                    if getattr(m, 'peri_ln', False):
                        mix = m.peri_tree_norm[l](mix)
                    if getattr(m, 'tree_branch_gain', None) is not None:
                        mix = m.tree_branch_gain[l].to(mix.dtype) * mix
                    if mem_out is not None:
                        mix = mix + mem_out
                    if getattr(m, 'peri_ln', False):
                        mix = m.peri_mix_norm[l](mix)
                x = x + mix
                xf_in = m.ffn_norm[l](x)
                if self.fconv_hist is not None:
                    w_fc = m.ffn_conv_w[l].float()
                    Kf = w_fc.shape[1]
                    hf = self.fconv_hist[l]
                    if hf is None:
                        hf = xf_in.new_zeros(Kf, xf_in.shape[-1], dtype=torch.float32)
                    hf = torch.cat([xf_in.float().unsqueeze(0), hf[:Kf - 1]], 0)
                    self.fconv_hist[l] = hf
                    xf_in = (xf_in.float() + (hf * w_fc.t()).sum(0)).to(xf_in.dtype)
                ffn_u = m._apply_ffn(xf_in, l)
                if getattr(m, 'block_mode', 'coupled') == 'clean_split' and getattr(m, 'peri_ln', False):
                    ffn_u = m.peri_ffn_norm[l](ffn_u)
                x = x + ffn_u
            elif getattr(m, 'block_mode', 'coupled') == 'sheaf_seq':
                if mem_out is not None:
                    x = x + m.peri_mix_norm[l](mem_out)
                xf_in = m.ffn_norm[l](x)
                if self.fconv_hist is not None:
                    w_fc = m.ffn_conv_w[l].float()
                    Kf = w_fc.shape[1]
                    hf = self.fconv_hist[l]
                    if hf is None:
                        hf = xf_in.new_zeros(Kf, xf_in.shape[-1], dtype=torch.float32)
                    hf = torch.cat([xf_in.float().unsqueeze(0), hf[:Kf - 1]], 0)
                    self.fconv_hist[l] = hf
                    xf_in = (xf_in.float() + (hf * w_fc.t()).sum(0)).to(xf_in.dtype)
                ffn_u = m.peri_ffn_norm[l](m._apply_ffn(xf_in, l))
                x = x + ffn_u
            else:
                mixed = m._apply_ffn(prefix, l)
                if m.resid_mode == 'add':
                    x = x + mixed
                else:
                    gate = m.blend_gate[l](prefix)
                    x = gate * mixed + (1.0 - gate) * x
            if stream_hist is not None:
                stream_hist.append(x)
            head_in = (m.stream_norm[l](x) if m.head_mode == 'stream'
                       else prefix)

        self.chunk_pos += 1
        return head_in

    @torch.no_grad()
    def append(self, token_id, geom=None, geom_block=0):
        m = self.model
        cm = getattr(m, 'chunk_mode', 'none')
        if cm == 'none':
            if geom is None and self._fast is not None:
                return self._fast.append(int(token_id))
            x = self._embed_position(int(token_id), self.t, geom, geom_block)
            head_in = self._step_backbone_vec(x)
            self.t += 1
            return m.apply_head(head_in.reshape(1, 1, -1))[0, 0]     # [vocab]
        tid = int(token_id)
        tok = torch.tensor([[tid]], dtype=torch.long, device=self.device)
        x_b = m.word_emb(tok)[0, 0]
        if m.b_enc is not None:
            x_enc = m.b_enc.step_one(x_b, self._b_enc_st)
        else:
            for blk, st_i in zip(m.b_enc_layers, self._b_enc_st):
                x_b = blk.step_one(x_b, st_i)
            x_enc = x_b
        if cm == 'spacebyte':
            is_boundary = True if self.t == 0 else bool(m._spacelike_lut[tid].item())
            p_t = 1.0 if is_boundary else 0.0
        else:
            hr = m.chunk_norm(x_enc.unsqueeze(0))[0]
            rq = F.normalize(m.chunk_rq(hr).float(), dim=-1, eps=1e-6)
            rk = F.normalize(m.chunk_rk(hr).float(), dim=-1, eps=1e-6)
            if self.t == 0:
                p_t = 1.0
                is_boundary = True
            else:
                cos_t = float((rq * self._prev_rk).sum().clamp(-1.0, 1.0).item())
                p_t = 0.5 * (1.0 - cos_t)
                is_boundary = (p_t >= 0.5)
            self._prev_rk = rk
        if is_boundary:
            u_m = m.chunk_up(m.chunk_up_norm(x_enc.unsqueeze(0)))[0]
            z_m = self._step_backbone_vec(u_m)
            if cm == 'hnet':
                self._z_bar = (p_t * z_m.float() + (1.0 - p_t) * self._z_bar.float()).to(x_enc.dtype)
            else:
                self._z_bar = z_m
        y_b = x_enc + m.chunk_down(self._z_bar.unsqueeze(0))[0]
        if m.b_dec is not None:
            y_dec = m.b_dec.step_one(y_b, self._b_dec_st)
        else:
            y_dec = y_b
            for blk, st_i in zip(m.b_dec_layers, self._b_dec_st):
                y_dec = blk.step_one(y_dec, st_i)
        h_dec = m.b_final_norm(y_dec.unsqueeze(0))[0]
        self.t += 1
        return m.apply_head(h_dec.reshape(1, 1, -1))[0, 0]

    def prefill(self, token_ids):
        """Feed a prompt; returns the logits after its last token."""
        logits = None
        for tid in token_ids:
            logits = self.append(int(tid))
        return logits

    def state_numel(self):
        """Number of tensor elements the decoder carries between appends
        (frontier nodes, disentangler neighbours, memories). Grows as
        log2(t), not t."""
        n = 0
        for per_layer in (self.pend, self.last_raw, getattr(self, 'fold_cache', None)):
            if per_layer is not None:
                for levels in per_layer:
                    n += sum(x.numel() for x in levels if x is not None)
        for per_layer in (self.hmem_M, self.hmem_kprev, self.hmem_M_chunk,
                          self.mem,
                          getattr(self, 'hmem_yhist', None),
                          getattr(self, 'sconv_hist', None),
                          getattr(self, 'fconv_hist', None),
                          getattr(self, 'ctx_num', None),
                          getattr(self, 'sheaf_prev_prefix', None)):
            if per_layer is not None:
                n += sum(x.numel() for x in per_layer if x is not None)
        for st in (self._b_enc_st, self._b_dec_st):
            if isinstance(st, list):
                for s_i in st:
                    n += sum(x.numel() for x in s_i.values() if x is not None)
            elif st is not None:
                n += sum(x.numel() for x in st.values() if x is not None)
        for x in (self._prev_rk, self._z_bar,
                  getattr(self, 'bstem_uhist', None),
                  getattr(self, 'bstem_vhist', None)):
            if x is not None:
                n += x.numel()
        return n
