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


class OperaDecoder:
    """Incremental decoder for OperaSpinorFenwickTree (fold_mode='left').

    Usage:
        dec = OperaDecoder(model)
        for tid in prompt_ids:
            logits = dec.append(tid)      # logits for the NEXT token
        # sample from logits, then dec.append(sampled) and repeat

    `append` returns the final-layer logits [vocab_size] at the position
    just appended (i.e. the distribution over the token that follows).
    """

    def __init__(self, model, device=None):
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
        self.reset()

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
        for per_layer in (self.pend, self.last_raw):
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
