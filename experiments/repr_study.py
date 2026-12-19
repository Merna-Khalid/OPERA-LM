"""Representation study: byte-level vs BPE OPERA, matched on TEXT.

THE MATCHING, AND THE ONE CONFOUND THAT SURVIVES IT
---------------------------------------------------
Both arms are built by `experiments/build_reprs.py` from the SAME
articles under the SAME seeded article-level split, and verified to
cover an identical 43,907,160 raw training bytes. With

    bytes  T=1024, batch 8  -> 8192 raw bytes of context per step
    bpe    T=290,  batch 8  -> 8195 raw bytes of context per step

step counts, tokens-of-text seen, and context windows all match. The
headline metric is **bits per byte**, the only quantity comparable
across tokenizations:

    bpb = (mean nats / unit) * (units / byte) / ln 2

with `units_per_byte` measured on the corpus (bytes 1.0000, bpe 0.2855).

PARAMETERS: TOTAL DIVERGES, COMPUTE DOES NOT
--------------------------------------------
At d=256 the two arms differ 10x in TOTAL parameters (0.89M vs 9.17M)
purely because embedding and head are `vocab x d` and vocab is 259 vs
16,384. Measured:

    arm          total       emb+head            non-embedding
    bytes_d256   893,191     132,608  (14.8%)    760,583
    bpe_d256   9,165,316   8,388,608  (91.5%)    776,708

**91.5% of the BPE model is a lookup table.** Its non-embedding
parameters -- every rotor, gate, norm and MLP that actually composes --
are within 2% of the byte model's. So `bytes_d256` vs `bpe_d256` is
already the compute-matched comparison: same architecture, same width,
same data, same steps, same bytes/step; only the input representation
and the size of the lookup table differ. That is the primary contrast
and it needs no correction.

Report total parameters alongside anyway, since a reader will ask, and
because it is the actual argument for byte-level at small scale: the
byte arm spends its budget on composition instead of on a table. The
width ladder (`bytes_d384`, `bytes_d512`) then shows what the byte side
buys by spending the saved parameters on compute -- 1.9M and 3.3M
non-embedding, i.e. 2.2x and 3.9x the BPE arm's compute, still at a
third of its total size.

    python experiments/repr_study.py --steps 3000
    python experiments/repr_study.py --arms bpe --steps 3000
"""
import argparse
import json
import math
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from opera_lm.reprs import nats_to_bpb                      # noqa: E402
from opera_lm.train import train                            # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')
# OPERA_RUNS relocates the run directory (Colab: a Drive folder, so
# checkpoints and the summary survive a disconnected runtime).
OUT = os.environ.get('OPERA_RUNS', os.path.join(ROOT, 'runs_reprs'))


def device_kernels(kw, device):
    """The arms name the Metal kernels (use_metal); on CUDA the same model
    runs on the Triton compose kernel instead (identical math: selftest /
    triton_kernel --test), and anywhere else on the eager path."""
    kw = dict(kw or {})
    if kw.pop('use_metal', False):
        if device == 'mps':
            kw['use_metal'] = True
        elif device == 'cuda':
            kw['use_triton'] = True
    return kw

# (name, repr, max_len, d, nb) -- corpora produced by build_reprs.py
ARMS = {
    'bytes_d256': ('bytes', 1024, 256, 64),
    'bytes_d384': ('bytes', 1024, 384, 96),
    'bytes_d512': ('bytes', 1024, 512, 128),
    'bpe_d256':   ('bpe',    290, 256, 64),
}

# Bistable-fold arms (docs/OPERA_Bistable_prereg.md). Same rung as
# bytes_d512 so its BPB (2.1317) is the incumbent number. 'mono' is the
# capacity-matched control: identical parameters, gain capped below 1 so
# bistability is unreachable. The contrast bi - mono isolates
# bistability rather than added capacity.
BIST = {'bist_off': 'off', 'bist_mono': 'mono', 'bist_bi': 'bi',
        'bist_bi_r1': 'bi', 'bist_bi_r4': 'bi'}
# rank of the gain bottleneck: 0 = per-block (falsified 2026-09-08),
# r>0 = the nb gains forced through r dimensions so they move together.
BIST_RANK = {'bist_bi_r1': 1, 'bist_bi_r4': 4}

# Over-relaxation arms (docs/OPERA_Relax_prereg.md). 'under' is the
# capacity-matched control: identical params, identical bitwise-incumbent
# init, gamma clamped at 1 so overshoot is unreachable.
RELAX = {'relax_off': 'off', 'relax_under': 'under', 'relax_over': 'over'}
# Level-balanced gradient (docs/OPERA_LevelGrad_prereg.md). beta=1.0 is
# bitwise the incumbent in BOTH forward and backward; beta>1 shifts the
# shared compose weights' gradient from shallow levels toward deep ones,
# normalised to mean 1 so it rebalances rather than rescales.
LGB = {'lgb_1_25': 1.25, 'lgb_1_5': 1.5, 'lgb_2_0': 2.0}
for _n in LGB:
    ARMS[_n] = ('bytes', 1024, 512, 128)

# RECIPE arms. Every byte run so far used train()'s defaults -- AdamW,
# cosine, no msup, no curriculum -- i.e. NONE of the improvements this
# project has already validated:
#   Muon lr 0.02 : 186.45 vs AdamW 224.88 (+38.4 PPL, pre-registered)
#   msup         : -9.87 PPL at the toy rung
#   curriculum   : parity on fewer tokens, stacks with msup
# RECIPE = the stacked recipe; the singles isolate each contribution.
RECIPE = {
    'rx_muon':   dict(optimizer='muon', muon_lr=0.02),
    'rx_msup':   dict(msup=True, msup_weight=0.1),
    'rx_full':   dict(optimizer='muon', muon_lr=0.02, msup=True,
                      msup_weight=0.1, curriculum=(128, 250),
                      lr_schedule='wsd'),
    # Stage 0 (docs/OPERA_Optimizer_prereg.md): pin the honest incumbent
    # before the LO-Muon comparison. 0a = fusion_gate into the Muon
    # partition (include-list, single variable, nothing else moves);
    # 0b = Muon-side decoupled weight decay (Moonshot recipe); then both.
    'rx_fgate':    dict(optimizer='muon', muon_lr=0.02,
                        muon_include='fusion_gate'),
    'rx_wd':       dict(optimizer='muon', muon_lr=0.02, muon_wd=0.01),
    'rx_fgate_wd': dict(optimizer='muon', muon_lr=0.02,
                        muon_include='fusion_gate', muon_wd=0.01),
    # Stage 1: LO-Muon (level-orthogonalized updates for the scale-tied
    # fusion weights; uniform = theory-free ablation, derived = the
    # Bernstein/Gluon-motivated w_l ~ 1/x_l weighting). Recipe = fgate+wd,
    # the expected stage-0 incumbent; amended if stage 0 crowns another.
    # Run ONLY after experiments/level_cosine.py (the kill-switch) says
    # the levels disagree.
    'lo_uniform': dict(optimizer='muon', muon_lr=0.02,
                       muon_include='fusion_gate', muon_wd=0.01,
                       lo_muon='uniform'),
    'lo_derived': dict(optimizer='muon', muon_lr=0.02,
                       muon_include='fusion_gate', muon_wd=0.01,
                       lo_muon='derived'),
}
for _n in RECIPE:
    ARMS[_n] = ('bytes', 1024, 512, 128)
# Over-relaxation RE-VALIDATION under the incumbent Muon recipe
# (OPERA_Relax_prereg.md ADDENDUM 2, 2026-09-09): the 2026-09-08 arms
# ran on the AdamW baseline; RM-H2 is the adopt-into-Path-A gate.
RELAX_M = {'relaxM_off': 'off', 'relaxM_under': 'under',
           'relaxM_over': 'over'}
RECIPE['relaxM_off'] = dict(optimizer='muon', muon_lr=0.02,
                            muon_include='fusion_gate', muon_wd=0.01)
RECIPE['relaxM_under'] = dict(optimizer='muon', muon_lr=0.02,
                              muon_include='fusion_gate', muon_wd=0.01)
RECIPE['relaxM_over'] = dict(optimizer='muon', muon_lr=0.02,
                             muon_include='fusion_gate', muon_wd=0.01)
# LEVEL-CONDITIONED compose weights (OPERA_LevelCond_prereg.md):
# lc_off re-runs the incumbent recipe in-family; lc_r8 is the arm.
RECIPE['lc_off'] = dict(optimizer='muon', muon_lr=0.02,
                        muon_include='fusion_gate', muon_wd=0.01,
                        level_cond_rank=0)
RECIPE['lc_r8'] = dict(optimizer='muon', muon_lr=0.02,
                       muon_include='fusion_gate', muon_wd=0.01,
                       level_cond_rank=8)
for _n in list(RELAX_M) + ['lc_off', 'lc_r8']:
    ARMS[_n] = ('bytes', 1024, 512, 128)
# SCALE-GRADED READOUT (docs/OPERA_ScaleGraded_prereg.md, REGISTERED
# 2026-09-13 before implementation): level-routed slot partition in the
# left fold. Slots [0,R) keep the classical fold; slots [R,nb) divide
# into G groups and a level-l block writes only group min(l, G-1).
# grade_off = fresh same-session incumbent control (recipe only, no
# grading) -- SG-H1's baseline. Zero new params in every arm.
GRADE = {'grade_r24': (24, 8), 'grade_full': (0, 8)}
for _n in ('grade_off', 'grade_r24', 'grade_full'):
    RECIPE[_n] = dict(optimizer='muon', muon_lr=0.02,
                      muon_include='fusion_gate', muon_wd=0.01)
    ARMS[_n] = ('bytes', 1024, 512, 128)
# STREAM / TREE-WIDTH ARMS (docs/OPERA_Stream_prereg.md -- set aside by
# Merna 2026-09-24; these run as EXPLORATORY arms, no gates). Stage 1
# (stream-side, all at d512 unless noted): st_off = fresh same-session
# incumbent; st_head = head reads LN(stream) (the fold head leaves the last
# layer's cross_mlp/blend_gate dead: 2.18M live of 3.29M); st_add = + additive
# pre-norm residual; st_auxw0 = aux-layer loss weight 0.5 -> 0; st_wide =
# fold-head incumbent at d640, the LIVE-param-matched control for st_head
# (3.32M vs 3.30M live). Stage 2 (fold/tree-side) runs on STAGE2_BASE,
# which stays the incumbent until a prereg amendment names the Stage-1
# winner; sx2_wide is the live-param-matched width control for sx2
# (d920 on the fold-head base, d800 on a stream-head base).
ARCH = {
    'st_off': {},
    'st_head': dict(head_mode='stream'),
    'st_add': dict(head_mode='stream', resid_mode='add'),
    'st_auxw0': dict(aux_weight=0.0),
    'st_wide': {},
    # Stage 1b: the residual question at depth (run with --layers 8
    # --steps 1500, the l8_probe budget; distinct names because the
    # summary is keyed by arm name).
    'st8_head': dict(head_mode='stream'),
    'st8_add': dict(head_mode='stream', resid_mode='add'),
    # Literature-scan arms (docs/OPERA_Literature_Scan_2026-09-24.md §5),
    # each single-variable on the incumbent: SAMuon-lite at the low end of
    # the paper's gamma grid (our batch is ~100x smaller than theirs);
    # identity-init rank-64 cross-slot mixing in the node; tied-gate 2x
    # state expansion.
    'x_sam': dict(samuon_gamma=3.54),
    'x_nmix': dict(node_mix_rank=64),
    'x_tie2': dict(state_mult=2, state_tie=True),
    # Redundancy-plan Phase 2 (docs/OPERA_Redundancy_Research_2026-09-24.md
    # §4/§5.3): innovation fold (2a) and causal disentangler (2b), rank 64,
    # each single-variable on the incumbent.
    'x_innov': dict(fold_innov_rank=64),
    'x_disent': dict(tree_disent_rank=64),
    # BASE 2 (2026-09-24): the stream head won (st_head -1.79% BPB,
    # -2.3% extrapolation vs st_off) and the downsweep fold computes the
    # same fold 2.6-2.7x faster per training step on MPS. Architecture
    # arms now run single-variable on this base.
    'b2_base': dict(head_mode='stream', fold_impl='downsweep'),
    'b2_tie2': dict(head_mode='stream', fold_impl='downsweep',
                    state_mult=2, state_tie=True),
    'b2_innov': dict(head_mode='stream', fold_impl='downsweep',
                     fold_innov_rank=64),
    'b2_disent': dict(head_mode='stream', fold_impl='downsweep',
                      tree_disent_rank=64),
    'b2_nmix': dict(head_mode='stream', fold_impl='downsweep',
                    node_mix_rank=64),
    # Seed replicates of b2_base (run with --seed 43 / --seed 44): the
    # measured noise band for base-2 comparisons. b2_base (seed 42) vs
    # st_head (same model, compact fold) differed by 0.7% BPB although
    # the two folds agree to bf16 rounding on the same weights/batch --
    # i.e. run-to-run trajectory variance, larger than the 0.25% seen
    # across incumbent runs.
    # Reruns of the three low-rank arms with lowrank_gain (direction on
    # Muon, magnitude on an AdamW scalar, zero-init): the plain versions
    # grew corrections of 1.3x / 6.6x / 30x their input under Muon.
    'b2g_innov': dict(head_mode='stream', fold_impl='downsweep',
                      fold_innov_rank=64, lowrank_gain=True),
    'b2g_disent': dict(head_mode='stream', fold_impl='downsweep',
                       tree_disent_rank=64, lowrank_gain=True),
    'b2g_nmix': dict(head_mode='stream', fold_impl='downsweep',
                     node_mix_rank=64, lowrank_gain=True),
    # Counterclockwise fold (fold_dir='both'): right-nested fold of the
    # prefix's blocks joined to the left fold by a zero-init per-slot gain
    # (path splitting, arXiv 1602.04478).
    'b2_ccw': dict(head_mode='stream', fold_impl='downsweep',
                   fold_dir='both'),
    # The ~100-byte plateau (docs/OPERA_Speed_and_Design_2026-09-24.md
    # §4.5): future-content objective (training-only head predicting the
    # hashed trigrams of the next 128 bytes, weight 0.1), and the base
    # trained 4x longer (run with --steps 12000) to test undertraining.
    'b2_fut': dict(head_mode='stream', fold_impl='downsweep',
                   future_bag=(128, 1024), future_weight=0.1),
    'b2_long': dict(head_mode='stream', fold_impl='downsweep'),
    # GRADIENT-SIDE arms against the ~100-byte plateau (gradient
    # starvation of the rare far-dependent positions): far-repeat loss
    # weighting (targets completing an 8-gram seen only >100 bytes back,
    # 4.7% of positions, weight 1+6), byte dropout 15% (posterior-collapse
    # fix), SAMuon-lite gamma 3.54 (bulk amplification).
    'b2_far': dict(head_mode='stream', fold_impl='downsweep',
                   far_weight=6.0, far_n=8, far_d=100),
    'b2_bdrop': dict(head_mode='stream', fold_impl='downsweep',
                     byte_dropout=0.15),
    'b2_sam': dict(head_mode='stream', fold_impl='downsweep',
                   samuon_gamma=3.54),
    # Speed: the fused Metal compose kernel (use_metal) -- same model as
    # eager (selftest test_metal_equivalence), 2.1x faster per training
    # step on top of the downsweep. Validation run: must land inside the
    # base-2 band (2.0058..2.0366) before becoming the default.
    'b2m_base': dict(head_mode='stream', fold_impl='downsweep',
                     use_metal=True),
    # second seed of the counterclockwise fold (b2_ccw: -1.3%, one seed),
    # on the (validated) Metal kernel
    'b2m_ccw_s43': dict(head_mode='stream', fold_impl='downsweep',
                        fold_dir='both', use_metal=True),
    # DEPTH (run with --layers 8): does depth move the ~128-byte MI onset?
    # d8_add: additive pre-norm residual (the blend highway closes at L=8:
    # prod(1-g) = 0.02); d8_blend: the current blend residual; d8_add_d256:
    # parameter-matched to the L=2/d512 base (~3.0M vs 3.3M).
    'd8_add': dict(head_mode='stream', resid_mode='add',
                   fold_impl='downsweep', use_metal=True),
    'd8_blend': dict(head_mode='stream', fold_impl='downsweep',
                     use_metal=True),
    'd8_add_d256': dict(head_mode='stream', resid_mode='add',
                        fold_impl='downsweep', use_metal=True),
    # Depth, retried with GPT-2 residual scaling (resid_init_scale='auto'
    # = 1/sqrt(2L)): additive residual + scaled init is near-isometric at
    # L=8 (1.05x/layer vs 1.38x add/default, 4.84x blend/default).
    'd8s_add': dict(head_mode='stream', resid_mode='add',
                    fold_impl='downsweep', use_metal=True,
                    resid_init_scale='auto'),
    'd8s_add_d256': dict(head_mode='stream', resid_mode='add',
                         fold_impl='downsweep', use_metal=True,
                         resid_init_scale='auto'),
    # RECALL (docs/OPERA_Recall_Research_2026-09-24.md §5b): quaternion
    # holographic memory, 128 slots per layer (512 dims = model width), on
    # the Metal base. Judged by the MI curve past ~128 bytes, the ICL
    # score (loss@500 - loss@50) and BPB vs the 5-run base band.
    'b2m_hmem128': dict(head_mode='stream', fold_impl='downsweep',
                        use_metal=True, hmem_nb=128),
    'b2m_hmem128_s43': dict(head_mode='stream', fold_impl='downsweep',
                            use_metal=True, hmem_nb=128),
    # the droop fix (Recall research §5d): per-slot multi-timescale decay,
    # fixed (content-independent) vs gated (data-dependent forget gate,
    # identical to fixed at init)
    'b2m_hmem128_fixed': dict(head_mode='stream', fold_impl='downsweep',
                              use_metal=True, hmem_nb=128,
                              hmem_decay='fixed'),
    'b2m_hmem128_gated': dict(head_mode='stream', fold_impl='downsweep',
                              use_metal=True, hmem_nb=128,
                              hmem_decay='gated'),
    'b2m_hmem128_gated_s43': dict(head_mode='stream', fold_impl='downsweep',
                                  use_metal=True, hmem_nb=128,
                                  hmem_decay='gated'),
    # short causal convolution (width 4, residual, zero-init taps) over the
    # memory's raw projection (Recall research §7: Canon layers / the
    # short conv of H3, Mamba, Based) -- keys describe 4 positions, not 1
    'b2m_hmem128_gated_conv4': dict(head_mode='stream', fold_impl='downsweep',
                                    use_metal=True, hmem_nb=128,
                                    hmem_decay='gated', hmem_conv=4),
    'b2m_hmem128_gated_conv4_s43': dict(head_mode='stream', fold_impl='downsweep',
                                        use_metal=True, hmem_nb=128,
                                        hmem_decay='gated', hmem_conv=4),
    # the gated memory trained 4x longer (run with --steps 12000), paired
    # with b2_long (the base at 12000 steps, seed 42)
    'b2m_hmem128_gated_long': dict(head_mode='stream', fold_impl='downsweep',
                                   use_metal=True, hmem_nb=128,
                                   hmem_decay='gated'),
    # SCALE-UP (Recall research §8): trained on the full Simple Wikipedia
    # pool (run with --packed assets/packed_bytes_T1024_all --steps 12000),
    # evaluated on the unchanged a20000 test sets. _full = same model as
    # b2m_hmem128_gated_long (data effect); w768 = 1.5x width, memory
    # slots = width / 4 as at d512 (width effect at equal tokens).
    'b2m_hmem128_gated_full': dict(head_mode='stream', fold_impl='downsweep',
                                   use_metal=True, hmem_nb=128,
                                   hmem_decay='gated'),
    'w768_hmem192_gated_full': dict(head_mode='stream', fold_impl='downsweep',
                                    use_metal=True, hmem_nb=192,
                                    hmem_decay='gated'),
    'b2g_nmix_s43': dict(head_mode='stream', fold_impl='downsweep',
                         node_mix_rank=64, lowrank_gain=True),
    'b2_tie2_s43': dict(head_mode='stream', fold_impl='downsweep',
                        state_mult=2, state_tie=True),
    'b2_base_s43': dict(head_mode='stream', fold_impl='downsweep'),
    'b2_base_s44': dict(head_mode='stream', fold_impl='downsweep'),
}
STAGE2_BASE = {}
ARCH.update({
    's2_base': dict(STAGE2_BASE),
    's2_foldgate': dict(STAGE2_BASE, fold_gate='separate'),
    's2_h0': dict(STAGE2_BASE, fold_h0=True),
    's2_sx2': dict(STAGE2_BASE, state_mult=2),
    's2_sx2_wide': dict(STAGE2_BASE),
})
for _n, _kw in ARCH.items():
    RECIPE[_n] = dict(optimizer='muon', muon_lr=0.02,
                      muon_include='fusion_gate', muon_wd=0.01, **_kw)
    ARMS[_n] = ('bytes', 1024, 512, 128)
ARMS['st_wide'] = ('bytes', 1024, 640, 160)
ARMS['w768_hmem192_gated_full'] = ('bytes', 1024, 768, 192)
ARMS['d8_add_d256'] = ('bytes', 1024, 256, 64)
ARMS['d8s_add_d256'] = ('bytes', 1024, 256, 64)
ARMS['s2_sx2_wide'] = (('bytes', 1024, 800, 200)
                       if STAGE2_BASE.get('head_mode') == 'stream'
                       else ('bytes', 1024, 920, 230))
for _n in RELAX:
    ARMS[_n] = ('bytes', 1024, 512, 128)
for _n, _m in BIST.items():
    ARMS[_n] = ('bytes', 1024, 512, 128)


# LARGE-MODEL arms (Recall research §8c), registered on demand from the
# name: fw_d{d}_L{L}[_suffix] = the gated-memory model at width d
# (memory slots d / 4, as in every memory arm), L layers; L > 2 uses the
# additive residual with GPT-2 init scaling. Suffix tokens (split on _)
# switch on the options that gained at every depth in the 2026-11 depth
# study: `ann` = aux loss annealed to 0 over the first half of training,
# `scK` = K-tap causal depthwise conv on the stream (e.g. sc4), `add` =
# additive residual at L = 2 as well. E.g. fw_d3072_L2_r20_ann_sc4.
# Unknown tokens (r20, ...) are labels only. Trained on a packed pool
# (--packed, e.g. FineWeb-Edu bytes) and tested on --test-pkl.
LAYERS = {}


# DEPTH, round 3 (2026-11): a depth comparison that can fail cleanly.
# Every arm uses the SAME residual (additive + 1/sqrt(2L) init) and the
# gated memory at d/4 slots, and the widths are parameter-matched to the
# L=2 arm (4.87M: d512 x L2 = 4,873,225; d364 x L4 = 4,854,939; d300 x L6).
# The earlier depth evidence compared an additive L4 against blend L2 on
# one seed. '_ann': the non-final layers' loss weight ramps 0.5 -> 0 over
# the first half of training (aux_anneal_frac=0.5; Al-Rfou et al. 2018) --
# at L=4 the final layer otherwise carries 40% of the loss. Seeds: run
# the bare name with --seed 42 and the _s43/_s44 names with --seed 43/44.
_DP = dict(head_mode='stream', fold_impl='downsweep', use_metal=True,
           hmem_decay='gated', resid_mode='add', resid_init_scale='auto')
for _sfx in ('', '_s43', '_s44'):
    for _nm, _d, _L, _extra in (
            ('dp2_d512', 512, 2, {}),
            ('dp2_d512_ann', 512, 2, dict(aux_anneal_frac=0.5)),
            ('dp4_d364', 364, 4, {}),
            ('dp4_d364_ann', 364, 4, dict(aux_anneal_frac=0.5)),
            ('dp6_d300', 300, 6, {}),
            ('dp6_d300_ann', 300, 6, dict(aux_anneal_frac=0.5)),
            # arm E: causal depthwise conv (4 taps) on the stream at each layer
            ('dp2_d512_ann_sc4', 512, 2, dict(aux_anneal_frac=0.5, stream_conv=4)),
            ('dp4_d364_ann_sc4', 364, 4, dict(aux_anneal_frac=0.5, stream_conv=4)),
            # depth at FIXED width vs width at the same parameters (9.48M):
            ('dp4_d512_ann', 512, 4, dict(aux_anneal_frac=0.5)),
            ('dp2_d720_ann', 720, 2, dict(aux_anneal_frac=0.5)),
            # the same pair trained 3x longer (run with --steps 9000); distinct
            # names so the 3000-step results are kept
            ('dp4_d512_ann_9k', 512, 4, dict(aux_anneal_frac=0.5)),
            ('dp2_d720_ann_9k', 720, 2, dict(aux_anneal_frac=0.5)),
            # Muon vs SOAP at 3x the steps (run with --steps 9000)
            ('dp2_d512_ann_9k', 512, 2, dict(aux_anneal_frac=0.5)),
            # the same pair on the full pool, so no sequence repeats (run with
            # --packed assets/packed_bytes_T1024_all --steps 9000)
            ('dp2_d512_ann_9kfull', 512, 2, dict(aux_anneal_frac=0.5)),
            # change of frame: the previous layer's update rotates each leaf
            ('dp4_d364_ann_frl', 364, 4, dict(aux_anneal_frac=0.5, frame_mode='linear')),
            ('dp4_d364_ann_frb', 364, 4, dict(aux_anneal_frac=0.5, frame_mode='block')),
            # memory keys as scaled rotors (normalized over all slots)
            ('dp2_d512_ann_kg', 512, 2, dict(aux_anneal_frac=0.5, hmem_key_norm='global')),
            # scale-balanced geometric product (geometric-mean magnitude)
            ('dp2_d512_ann_pb', 512, 2, dict(aux_anneal_frac=0.5, product_scale='balanced')),
            # slow context trace: running means of the stream at fixed
            # half-lives (bytes), zero-init per-channel gains
            ('dp2_d512_ann_ctx', 512, 2, dict(aux_anneal_frac=0.5, ctx_trace=(32, 128, 512))),
            # node ablation, retrained: no product / a non-geometric
            # bilinear term (componentwise product) in its place
            ('dp2_d512_ann_noprod', 512, 2, dict(aux_anneal_frac=0.5, node_product='none')),
            ('dp2_d512_ann_hadprod', 512, 2, dict(aux_anneal_frac=0.5, node_product='hadamard'))):
        _n = _nm + _sfx
        _dp_kw = {**_DP, 'hmem_nb': _d // 4, **_extra}
        ARCH.setdefault(_n, _dp_kw)
        RECIPE[_n] = dict(optimizer='muon', muon_lr=0.02,
                          muon_include='fusion_gate', muon_wd=0.01,
                          **_dp_kw)
        # SOAP instead of Muon on the same matrix groups, three learning
        # rates around the reference default (3e-3)
        if _nm == 'dp2_d512_ann':
            for _lr, _t in ((1e-3, '1e3'), (3e-3, '3e3'), (1e-2, '1e2')):
                _m = f'{_nm}_soap{_t}{_sfx}'
                RECIPE[_m] = dict(RECIPE[_n], matrix_opt='soap', muon_lr=_lr)
                ARMS[_m] = ('bytes', 1024, _d, _d // 4)
                LAYERS[_m] = _L
            # who updates the per-block 3x3 maps: AdamW, or the rotor
            # update that keeps them exact rotations (Muon and SOAP on the
            # rest)
            for _base, _bt in ((_n, ''), (f'{_nm}_soap3e3{_sfx}', '_soap3e3')):
                for _ro in ('adamw', 'rotor'):
                    _m = f'{_nm}{_bt}_rot{_ro}{_sfx}'
                    RECIPE[_m] = dict(RECIPE[_base], rot_opt=_ro)
                    ARMS[_m] = ('bytes', 1024, _d, _d // 4)
                    LAYERS[_m] = _L
        if _nm in ('dp2_d512_ann_ctx', 'dp2_d512_ann_9k', 'dp2_d512_ann_9kfull'):
            _m = f"dp2_d512_ann_soap3e3_{_nm.rsplit('_', 1)[1]}{_sfx}"
            RECIPE[_m] = dict(RECIPE[_n], matrix_opt='soap', muon_lr=3e-3)
            ARMS[_m] = ('bytes', 1024, _d, _d // 4)
            LAYERS[_m] = _L
        ARMS[_n] = ('bytes', 1024, _d, _d // 4)
        LAYERS[_n] = _L
    # ROTATIONS: the b2m_hmem128_gated recipe with the per-block 3x3 maps
    # frozen at init -- what the compiled CUDA ladder trained by accident.
    # Compare with b2m_hmem128_gated / _s43 (same seeds, same steps).
    _n = 'b2m_hmem128_gated_rotfrz' + _sfx
    RECIPE[_n] = dict(optimizer='muon', muon_lr=0.02,
                      muon_include='fusion_gate', muon_wd=0.01,
                      head_mode='stream', fold_impl='downsweep',
                      use_metal=True, hmem_nb=128, hmem_decay='gated',
                      freeze_substr='rot_free')
    ARMS[_n] = ('bytes', 1024, 512, 128)
    # MIRAS / Nested Learning Stage-1 arms (docs/OPERA_MIRAS_CMS_prereg.md):
    # single-variable on dp2_d512_ann across paired seeds 42/43/44.
    for _nm, _extra in (
            ('mc_off', {}),
            ('mc_hebb_nb168', dict(hmem_nb=168)),
            ('mc_yaad_l2', dict(hmem_rule='yaad_l2', hmem_chunk=16)),
            ('mc_yaad_huber', dict(hmem_rule='yaad_huber', hmem_chunk=16)),
            ('mc_cms_036', dict(hmem_cms=((0, 64), (3, 32), (6, 32)))),
            ('sk_prefix', dict(hmem_key_src='prefix')),
            ('sk_fact512', dict(hmem_nb=512, hmem_rank=96, hmem_fg_rank=64)),
            ('sk_hebb160', dict(hmem_nb=160)),
            ('sk_cms_128_16_16', dict(hmem_nb=160, hmem_cms=((0, 128), (3, 16), (6, 16)))),
            ('stk_np_hebb160', dict(node_product='none', hmem_nb=160)),
            ('stk_np_cms', dict(node_product='none', hmem_nb=160,
                                hmem_cms=((0, 128), (3, 16), (6, 16)))),
            ('stk_np_cms_sc4', dict(node_product='none', hmem_nb=160,
                                    hmem_cms=((0, 128), (3, 16), (6, 16)),
                                    stream_conv=4))):
        _m = _nm + _sfx
        _kw = {**_DP, 'hmem_nb': 128, **_extra}
        ARCH[_m] = _kw
        RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                          muon_include='fusion_gate', muon_wd=0.01,
                          aux_anneal_frac=0.5, **_kw)
        ARMS[_m] = ('bytes', 1024, 512, 128)
        LAYERS[_m] = 2
    for _nm, _d, _L, _extra in (
            ('s2_d512_L4_np_hebb160_sc4', 512, 4,
             dict(node_product='none', hmem_nb=160, stream_conv=4)),
            ('s2_d512_L4_stk', 512, 4,
             dict(node_product='none', hmem_nb=160,
                  hmem_cms=((0, 128), (3, 16), (6, 16)), stream_conv=4)),
            ('s2_d720_L2_np_hebb228_sc4', 720, 2,
             dict(node_product='none', hmem_nb=228, stream_conv=4)),
            ('s2_d720_L2_stk', 720, 2,
             dict(node_product='none', hmem_nb=228,
                  hmem_cms=((0, 180), (3, 24), (6, 24)), stream_conv=4))):
        _m = _nm + _sfx
        _kw = {**_DP, 'hmem_nb': _d // 4, **_extra}
        ARCH[_m] = _kw
        RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                          muon_include='fusion_gate', muon_wd=0.01,
                          aux_anneal_frac=0.5, **_kw)
        ARMS[_m] = ('bytes', 1024, _d, _d // 4)
        LAYERS[_m] = _L
    # Macro-Block & Readout Study (docs/OPERA_MacroBlock_prereg.md, Stage 1a):
    for _nm, _extra in (
            ('mb_base', dict(node_product='none', hmem_nb=160, stream_conv=4)),
            ('mb_ctrl_57m', dict(node_product='none', hmem_nb=208, stream_conv=4,
                                 trim_fusion_gate=True)),
            ('mb_split_swiglu', dict(node_product='none', hmem_nb=160, stream_conv=4,
                                     block_mode='split', ffn_type='swiglu',
                                     ffn_dim=576, trim_fusion_gate=True)),
            ('mb_og_norm', dict(node_product='none', hmem_nb=160, stream_conv=4,
                                hmem_in_norm=True, hmem_out_gate=True,
                                trim_fusion_gate=True)),
            ('mb_qresid', dict(node_product='none', hmem_nb=160, stream_conv=4,
                               hmem_in_norm=True, hmem_q_mode='resid',
                               trim_fusion_gate=True))):
        _m = _nm + _sfx
        _kw = {**_DP, **_extra}
        ARCH[_m] = _kw
        RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                          muon_include='fusion_gate', muon_wd=0.01,
                          aux_anneal_frac=0.5, **_kw)
        ARMS[_m] = ('bytes', 1024, 512, 128)
        LAYERS[_m] = 2
    # Iso-Parameter hmem_nb Allocation & Saturation Study
    # (docs/OPERA_MemAlloc_prereg.md):
    for _nm, _d, _extra in (
            ('ma_d448_h292', 448,
             dict(node_product='none', hmem_nb=292, stream_conv=4,
                  trim_fusion_gate=True)),
            ('ma_d384_h400', 384,
             dict(node_product='none', hmem_nb=400, stream_conv=4,
                  trim_fusion_gate=True)),
            ('ma_d384_h400_pool', 384,
             dict(node_product='none', hmem_nb=400, stream_conv=4,
                  trim_fusion_gate=True)),
            ('ma_d320_h536', 320,
             dict(node_product='none', hmem_nb=536, stream_conv=4,
                  trim_fusion_gate=True)),
            ('ma_d384_h384_split', 384,
             dict(node_product='none', hmem_nb=384, stream_conv=4,
                  trim_fusion_gate=True, block_mode='split',
                  ffn_type='swiglu', ffn_dim=448)),
            ('ma_d512_h320', 512,
             dict(node_product='none', hmem_nb=320, stream_conv=4,
                  trim_fusion_gate=True))):
        _m = _nm + _sfx
        _kw = {**_DP, **_extra}
        ARCH[_m] = _kw
        RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                          muon_include='fusion_gate', muon_wd=0.01,
                          aux_anneal_frac=0.5, **_kw)
        ARMS[_m] = ('bytes', 1024, _d, _d // 4)
        LAYERS[_m] = 2
    # Small-Block Selective-Erase Gated Delta-Rule Study
    # (docs/OPERA_GDelta_prereg.md):
    for _nm, _extra in (
            ('gd_p4_h372', dict(node_product='none', hmem_nb=372,
                                stream_conv=4, trim_fusion_gate=True,
                                hmem_rule='gdelta', hmem_delta_p=4,
                                hmem_delta_beta_max=1.0)),
            ('gd_p4_h372_b2', dict(node_product='none', hmem_nb=372,
                                   stream_conv=4, trim_fusion_gate=True,
                                   hmem_rule='gdelta', hmem_delta_p=4,
                                   hmem_delta_beta_max=2.0)),
            ('gd_p8_h200', dict(node_product='none', hmem_nb=200,
                                stream_conv=4, trim_fusion_gate=True,
                                hmem_rule='gdelta', hmem_delta_p=8,
                                hmem_delta_beta_max=1.0)),
            ('gd_p8_h200_b2', dict(node_product='none', hmem_nb=200,
                                   stream_conv=4, trim_fusion_gate=True,
                                   hmem_rule='gdelta', hmem_delta_p=8,
                                   hmem_delta_beta_max=2.0))):
        for _tag_sfx in ('', '_pool'):
            _m = _nm + _tag_sfx + _sfx
            _kw = {**_DP, **_extra}
            ARCH[_m] = _kw
            RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                              muon_include='fusion_gate', muon_wd=0.01,
                              aux_anneal_frac=0.5, **_kw)
            ARMS[_m] = ('bytes', 1024, 384, 96)
            LAYERS[_m] = 2
    # Two-Part Falsification Study (docs/OPERA_Falsify_Tree_and_RoPE_prereg.md):
    for _nm, _extra in (
            ('gd_notree_h200', dict(tree_mode='off', node_product='none',
                                    hmem_nb=200, stream_conv=4,
                                    trim_fusion_gate=False, hmem_rule='gdelta',
                                    hmem_delta_p=8, hmem_delta_beta_max=1.0)),
            ('gd_notree_h215', dict(tree_mode='off', node_product='none',
                                    hmem_nb=215, stream_conv=4,
                                    trim_fusion_gate=False, hmem_rule='gdelta',
                                    hmem_delta_p=8, hmem_delta_beta_max=1.0)),
            ('gd_p8_h200_pool_9k', dict(node_product='none', hmem_nb=200,
                                        stream_conv=4, trim_fusion_gate=True,
                                        hmem_rule='gdelta', hmem_delta_p=8,
                                        hmem_delta_beta_max=1.0))):
        _m = _nm + _sfx
        _kw = {**_DP, **_extra}
        ARCH[_m] = _kw
        RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                          muon_include='fusion_gate', muon_wd=0.01,
                          aux_anneal_frac=0.5, **_kw)
        ARMS[_m] = ('bytes', 1024, 384, 96)
        LAYERS[_m] = 2
    # GDelta-v2 Architectural Bottleneck Sweep (docs/OPERA_GDelta_v2_prereg.md, Stage 1a):
    _GD2_BASE = dict(node_product='none', stream_conv=4, trim_fusion_gate=True,
                     hmem_rule='gdelta', hmem_delta_p=8, hmem_delta_beta_max=1.0)
    for _nm, _d, _L, _arch_ex, _rec_ex in (
            ('gd2_p16_h104', 384, 2, dict(hmem_nb=104, hmem_delta_p=16), {}),
            ('gd2_p32_h53',  384, 2, dict(hmem_nb=53,  hmem_delta_p=32), {}),
            ('gd2_hconv4',   384, 2, dict(hmem_nb=199, hmem_conv=4), {}),
            ('gd2_qgated',   384, 2, dict(hmem_nb=153, hmem_q_mode='gated_resid'), {}),
            ('gd2_L3_d320',  320, 3, dict(hmem_nb=159), {}),
            ('gd2_so3',      384, 2, dict(hmem_nb=200, rot_mode='so3'), {}),
            ('gd2_noaux',    384, 2, dict(hmem_nb=200), dict(aux_weight=0.0))):
        _m = _nm + _sfx
        _kw = {**_DP, **_GD2_BASE, **_arch_ex}
        ARCH[_m] = _kw
        RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                          muon_include='fusion_gate', muon_wd=0.01,
                          aux_anneal_frac=0.5, **_kw, **_rec_ex)
        ARMS[_m] = ('bytes', 1024, _d, _d // 4)
        LAYERS[_m] = _L
    # GDelta-v3 Deep Structural Bottleneck Sweep (docs/OPERA_GDelta_v3_Structural_prereg.md):
    for _nm, _arch_ex in (
            ('gd3_clean_split', dict(hmem_nb=200, block_mode='clean_split',
                                     ffn_type='swiglu', ffn_dim=384)),
            ('gd3_tree_cond',   dict(hmem_nb=200, hmem_in_norm=True,
                                     hmem_tree_cond=True)),
            ('gd3_headnorm_og', dict(hmem_nb=153, hmem_in_norm=True,
                                     hmem_head_norm=True, hmem_out_gate=True)),
            ('gd3_logdecay_b2', dict(hmem_nb=200, hmem_decay='log_gated',
                                     hmem_delta_beta_max=2.0)),
            ('gd3_fenwick_attn', dict(hmem_nb=139, fenwick_attn_heads=8))):
        _m = _nm + _sfx
        _kw = {**_DP, **_GD2_BASE, **_arch_ex}
        ARCH[_m] = _kw
        RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                          muon_include='fusion_gate', muon_wd=0.01,
                          aux_anneal_frac=0.5, **_kw)
        ARMS[_m] = ('bytes', 1024, 384, 96)
        LAYERS[_m] = 2
    # OPERA-Lattice Cross-Layer Integration Sweep (docs/OPERA_Lattice_prereg.md):
    _LAT_BASE = dict(block_mode='clean_split', ffn_type='swiglu', ffn_dim=320,
                     hmem_in_norm=True, hmem_tree_cond=True)
    for _nm, _arch_ex in (
            ('lat_ctrl_L3',     dict(hmem_nb=159)),
            ('lat_mem_L3',      dict(hmem_nb=157, hmem_lattice=True)),
            ('lat_full_L3_p8',  dict(hmem_nb=157, hmem_lattice=True,
                                     tree_lattice=True, dense_stream=True)),
            ('lat_full_L3_p16', dict(hmem_nb=80, hmem_delta_p=16,
                                     hmem_lattice=True, tree_lattice=True,
                                     dense_stream=True)),
            ('lat2_peri_L3',    dict(hmem_nb=158, peri_ln=True)),
            ('lat2_rwkv_mhc_L3_p8', dict(hmem_nb=157, peri_ln=True,
                                         hmem_v0_lerp=True,
                                         dense_stream='convex')),
            ('lat2_yoco_L3_p8', dict(hmem_nb=156, peri_ln=True,
                                     hmem_v0_lerp=True, hmem_lattice='yoco',
                                     dense_stream='convex')),
            ('lat2_rwkv_mhc_L3_p16', dict(hmem_nb=82, hmem_delta_p=16,
                                          peri_ln=True, hmem_v0_lerp=True,
                                          dense_stream='convex')),
            ('lat2_yoco_L3_p16', dict(hmem_nb=81, hmem_delta_p=16,
                                      peri_ln=True, hmem_v0_lerp=True,
                                      hmem_lattice='yoco',
                                      dense_stream='convex'))):
        for _tag_sfx in ('', '_pool', '_pool_9k'):
            _m = _nm + _tag_sfx + _sfx
            _kw = {**_DP, **_GD2_BASE, **_LAT_BASE, **_arch_ex}
            ARCH[_m] = _kw
            RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                              muon_include='fusion_gate', muon_wd=0.01,
                              aux_anneal_frac=0.5, aux_weight=0.0, **_kw)
            ARMS[_m] = ('bytes', 1024, 320, 80)
            LAYERS[_m] = 3
    # Stage 4 Frontier Sweep (docs/OPERA_Stage4_Frontier_prereg.md):
    _S4_BASE = dict(block_mode='clean_split', ffn_type='swiglu', ffn_dim=320,
                    hmem_in_norm=True, hmem_tree_cond=True, hmem_delta_p=16,
                    peri_ln=True, hmem_v0_lerp=True, dense_stream='convex')
    for _nm, _arch_ex, _rec_ex in (
            ('s4_kda_neg_p16',      dict(hmem_nb=80, hmem_kda_decay=True,
                                         hmem_delta_beta_max=2.0,
                                         hmem_beta_init_bias=-1.1), {}),
            ('s4_qgate_conv_p16',   dict(hmem_nb=77, hmem_conv=4,
                                         hmem_q_mode='head_map',
                                         hmem_out_gate='lora_sigmoid'), {}),
            ('s4_loglin_hymba_p16', dict(hmem_nb=75, hymba_sym_norm=True,
                                         fenwick_loglin=True,
                                         fold_gate='separate'), {}),
            ('s4_relu2_canon_p16',  dict(hmem_nb=79, ffn_type='relu2',
                                         ffn_dim=552, ffn_conv=4), {}),
            ('s4_mtp4_swa_p16',     dict(hmem_nb=82),
                                    dict(mtp_k=4, mtp_weight=0.3,
                                         swa_frac=0.20, swa_every=25))):
        for _tag_sfx in ('', '_pool', '_pool_9k'):
            _m = _nm + _tag_sfx + _sfx
            _kw = {**_DP, **_GD2_BASE, **_S4_BASE, **_arch_ex}
            ARCH[_m] = _kw
            RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                              muon_include='fusion_gate', muon_wd=0.01,
                              aux_anneal_frac=0.5, aux_weight=0.0,
                              **_kw, **_rec_ex)
            ARMS[_m] = ('bytes', 1024, 320, 80)
            LAYERS[_m] = 3
    # Stage 5 H-OPERA Sweep (docs/OPERA_Stage5_HOPERA_prereg.md):
    _S5_BASE = dict(block_mode='clean_split', ffn_type='swiglu',
                    hmem_in_norm=True, hmem_tree_cond=True, tree_gate_init=0.5,
                    sym_branch_scale=True, hmem_rule='gdelta_qkv', hmem_conv=4,
                    hmem_delta_p=16, peri_ln=True, hmem_v0_lerp=True,
                    dense_stream='convex')
    for _nm, _d_m, _arch_ex, _rec_ex in (
            ('s5_qkv_ctrl_p16',    320, dict(ffn_dim=320, hmem_nb=61,
                                             chunk_mode='none'), {}),
            ('s5_hopera_space_p16', 384, dict(ffn_dim=384, hmem_nb=33,
                                              chunk_mode='spacebyte',
                                              d_byte=192, hmem_b_nb=16,
                                              hmem_b_p=16, ffn_b_dim=192), {}),
            ('s5_hopera_hnet_p16',  384, dict(ffn_dim=384, hmem_nb=32,
                                              chunk_mode='hnet', chunk_ratio=4.5,
                                              d_byte=192, hmem_b_nb=16,
                                              hmem_b_p=16, ffn_b_dim=192),
                                         dict(chunk_ratio_weight=0.03))):
        for _tag_sfx in ('', '_pool', '_pool_9k'):
            _m = _nm + _tag_sfx + _sfx
            _kw = {**_DP, **_GD2_BASE, **_S5_BASE, **_arch_ex}
            ARCH[_m] = _kw
            RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                              muon_include='fusion_gate', muon_wd=0.01,
                              aux_anneal_frac=0.5, aux_weight=0.0,
                              **_kw, **_rec_ex)
            ARMS[_m] = ('bytes', 1024, _d_m, _d_m // 4)
            LAYERS[_m] = 3
    # OPERA-v10 Theoretical Revision (docs/OPERA_v10_Theoretical_Revision_prereg.md):
    _V10_MTP_REC = dict(mtp_k=4, mtp_weight=0.3, swa_frac=0.20, swa_every=25)
    for _nm, _d_m, _arch_ex, _rec_ex in (
            ('v10_sheaf_seq_p32', 320,
             dict(block_mode='sheaf_seq', ffn_type='swiglu', ffn_dim=320,
                  hmem_rule='gdelta', hmem_delta_p=32, hmem_nb=38, hmem_conv=4,
                  hmem_in_norm=True, hmem_tree_cond=False, peri_ln=True,
                  hmem_v0_lerp=True, dense_stream='convex'),
             _V10_MTP_REC),
            ('s5b_hopera_hnet_iso', 512,
             dict(block_mode='clean_split', ffn_type='swiglu', ffn_dim=512,
                  hmem_rule='gdelta', hmem_delta_p=16, hmem_nb=108,
                  hmem_in_norm=True, hmem_tree_cond=True, peri_ln=True,
                  hmem_v0_lerp=True, dense_stream='convex',
                  chunk_mode='hnet', chunk_ratio=4.5, codec_layers=2,
                  codec_rule='gdelta', d_byte=256, hmem_b_nb=28, hmem_b_p=16,
                  ffn_b_dim=256),
             dict(chunk_ratio_weight=0.03, **_V10_MTP_REC))):
        for _tag_sfx in ('', '_pool', '_pool_9k'):
            _m = _nm + _tag_sfx + _sfx
            _kw = {**_DP, **_GD2_BASE, **_arch_ex}
            ARCH[_m] = _kw
            RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                              muon_include='fusion_gate', muon_wd=0.01,
                              aux_anneal_frac=0.5, aux_weight=0.0,
                              **_kw, **_rec_ex)
            ARMS[_m] = ('bytes', 1024, _d_m, _d_m // 4)
            LAYERS[_m] = 3
    # OPERA-v11 Step-by-Step Bottleneck Ablations (docs/OPERA_v11_Bottleneck_Ablations_prereg.md):
    _V11_BASE = dict(block_mode='sheaf_seq', ffn_type='swiglu', ffn_dim=320,
                     hmem_rule='gdelta', hmem_delta_p=32, hmem_nb=38, hmem_conv=4,
                     hmem_in_norm=True, hmem_tree_cond=False, peri_ln=True,
                     hmem_v0_lerp=True, dense_stream='convex')
    for _nm, _arch_ex in (
            ('v11a_pericob_p32',
             dict(peri_cob_norm=True)),
            ('v11b_logdecay_p32',
             dict(peri_cob_norm=True, hmem_decay='log_gated')),
            ('v11b_logdecay_only_p32',
             dict(hmem_decay='log_gated')),
            ('v11c_bytestem_p32',
             dict(peri_cob_norm=True, hmem_decay='log_gated',
                  byte_stem_dim=112, hmem_nb=37)),
            ('v11c_pericob_bytestem_p32',
             dict(peri_cob_norm=True, byte_stem_dim=112, hmem_nb=37)),
            ('v11c_log_bytestem_p32',
             dict(hmem_decay='log_gated', byte_stem_dim=112, hmem_nb=37)),
            ('v11c_bytestem_only_p32',
             dict(byte_stem_dim=112, hmem_nb=37))):
        for _tag_sfx in ('', '_pool', '_pool_9k'):
            _m = _nm + _tag_sfx + _sfx
            _kw = {**_DP, **_GD2_BASE, **_V11_BASE, **_arch_ex}
            ARCH[_m] = _kw
            RECIPE[_m] = dict(optimizer='muon', muon_lr=0.02,
                              muon_include='fusion_gate', muon_wd=0.01,
                              aux_anneal_frac=0.5, aux_weight=0.0,
                              **_kw, **_V10_MTP_REC)
            ARMS[_m] = ('bytes', 1024, 320, 80)
            LAYERS[_m] = 3


def scale_arm(name):
    import re
    m = re.match(r'^fw_d(\d+)_L(\d+)(?:_\w+)?$', name)
    if not m or name in ARMS:
        return
    d, L = int(m[1]), int(m[2])
    toks = name.split('_')[3:]
    if any(t in toks for t in ('v11', 'v10tok', 'gdnotree')):
        from opera_lm import opera_v11_arch_kwargs, opera_gdelta_notree_arch_kwargs
        tok_mode = ('v10tok' in toks)
        if 'gdnotree' in toks:
            kw = dict(opera_gdelta_notree_arch_kwargs(d, L), use_metal=True)
        else:
            kw = dict(opera_v11_arch_kwargs(d, L, token_mode=tok_mode), use_metal=True)
        for k in ('nb', 'pe_mode', 'fold_mode', 'rot_mode'):
            kw.pop(k, None)
        ARCH[name] = kw
        RECIPE[name] = dict(optimizer='muon', muon_lr=0.02,
                            muon_include='fusion_gate', muon_wd=0.01,
                            aux_anneal_frac=0.5, aux_weight=0.0,
                            mtp_k=4, mtp_weight=0.3, swa_frac=0.20, swa_every=25,
                            **kw)
        ARMS[name] = ('bpe' if tok_mode else 'bytes', 1024, d, d // 4)
        LAYERS[name] = L
        return
    kw = dict(head_mode='stream', fold_impl='downsweep', use_metal=True,
              hmem_nb=d // 4, hmem_decay='gated')
    if L > 2 or 'add' in toks:
        kw.update(resid_mode='add', resid_init_scale='auto')
    train_kw = {}
    for t in toks:
        if re.fullmatch(r'sc[1-8]', t):
            kw['stream_conv'] = int(t[2:])
        elif t == 'ann':
            train_kw['aux_anneal_frac'] = 0.5
    ARCH[name] = kw
    RECIPE[name] = dict(optimizer='muon', muon_lr=0.02,
                        muon_include='fusion_gate', muon_wd=0.01,
                        **kw, **train_kw)
    ARMS[name] = ('bytes', 1024, d, d // 4)
    LAYERS[name] = L


def write_summary_row(path, name, row):
    """Write ONE arm's row: re-read the file right before writing and replace
    only that row, then write-then-rename. The old code dumped a copy read
    when the run started, so any row another session added during a
    multi-day run was silently dropped."""
    cur = {}
    if os.path.exists(path):
        with open(path) as f:
            cur = json.load(f)
    cur[name] = row
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(cur, f, indent=2)
    os.replace(tmp, path)


def load_corpus(repr_mode, T, max_articles):
    cache = os.path.join(
        ROOT, 'assets', f'corpus_{repr_mode}_T{T}_a{max_articles}.pkl')
    if not os.path.exists(cache):
        raise SystemExit(
            f"missing {cache}\nrun: python experiments/build_reprs.py "
            f"--max-articles {max_articles}")
    with open(cache, 'rb') as f:
        return pickle.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arms', nargs='+', default=list(ARMS))
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--max-articles', type=int, default=20000)
    p.add_argument('--eval-cap', type=int, default=2048,
                   help='cap on eval_max_len; affects extrapolation '
                        'buckets only, never the in-length BPB gate')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default=None)
    p.add_argument('--packed', default=None,
                   help='train on a packed pool (experiments/build_packed.py, '
                        'e.g. assets/packed_bytes_T1024_all); evaluation stays '
                        'on the --max-articles corpus test sets, whose articles '
                        'the pool excludes by construction')
    p.add_argument('--save-every', type=int, default=0,
                   help='mid-training checkpoint cadence (steps); with '
                        '--resume a restarted run continues exactly')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--muon-lr-scale', type=float, default=None,
                   help='multiply the Muon step size by this factor for the '
                        'rest of training; unlike --muon-lr it never changes '
                        'the checkpoint tag, so it is safe to vary across a '
                        '--resume of the same run (Recall research §8f: use '
                        'this, not a lower base LR, to calm a run that is '
                        'skipping non-finite gradients often)')
    p.add_argument('--max-lr-scale', type=float, default=None,
                   help='multiply the Adam-group max_lr by this factor '
                        '(recipe default 1e-3); pair with --muon-lr-scale '
                        'when raising --batch above the protocol 32 '
                        '(sqrt(batch/32) scaling). Unlike a raw --max-lr it '
                        'applies through the recipe, and the value must be '
                        'kept constant across --resume sessions of the same '
                        'run (train() puts max_lr in the checkpoint tag)')
    p.add_argument('--grad-clip', type=float, default=None,
                   help='gradient-norm clip threshold (default in train(): '
                        '1.0); also safe to vary across --resume')
    p.add_argument('--test-pkl', default=None,
                   help='in-training test sets from this .test.pkl '
                        '(build_fineweb_bytes.py) instead of the '
                        '--max-articles corpus; needs --packed')
    p.add_argument('--pool-test', default=None,
                   help='also score the finished arm on the pool test sets '
                        '(experiments/eval_pool.py), e.g. '
                        'assets/packed_bytes_T1024_all')
    p.add_argument('--lr-schedule', default=None, choices=['cosine', 'wsd'],
                   help='override recipe lr_schedule (cosine or wsd)')
    p.add_argument('--wsd-decay-frac', type=float, default=None,
                   help='final fraction of steps for WSD linear decay')
    p.add_argument('--milestone-steps', type=int, nargs='*', default=[],
                   help='optional step counts (1-indexed) to snapshot clean '
                        'model weights as opera_milestone_step<K>.pt')
    p.add_argument('--grad-checkpoint', default=None, choices=['', 'layer', 'level'],
                   help='activation checkpointing mode')
    p.add_argument('--accum', type=int, default=None,
                   help='gradient accumulation micro-steps per optimizer update')
    p.add_argument('--triton-v3', action='store_true',
                   help='enable Flash-OPERA v3.1 Triton kernels on CUDA')
    args = p.parse_args()

    if args.device is None:
        import torch
        args.device = ('cuda' if torch.cuda.is_available() else
                       'mps' if torch.backends.mps.is_available()
                       else 'cpu')
    os.makedirs(OUT, exist_ok=True)
    summary_path = os.path.join(OUT, 'repr_summary.json')
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)

    for name in args.arms:
        if name in summary:
            if args.pool_test and not summary[name].get('pool_eval'):
                # training finished and the summary row was written on an
                # earlier run whose pool eval crashed (observed: missing
                # Simple-Wiki assets killed score_arm right AFTER the final
                # checkpoint + FineWeb eval were saved) -- backfill the
                # missing column instead of skipping the arm entirely
                scale_arm(name)
                _, T_back, _, _ = ARMS[name]
                from eval_pool import score_arm, test_sets
                pe = score_arm(name, test_sets(args.pool_test, T_back,
                                               args.test_pkl),
                               args.device, T_back)
                summary[name]['pool_eval'] = pe
                write_summary_row(summary_path, name, summary[name])
                print(f"  [{name}] pool eval BPB (backfilled): " +
                      "  ".join(f"{k} {v:.4f}" for k, v in pe.items()))
            else:
                print(f"[skip] {name} already in {summary_path}")
            continue
        scale_arm(name)
        repr_mode, T, d, nb = ARMS[name]
        layers = LAYERS.get(name, args.layers)
        packed_abs = (os.path.join(ROOT, args.packed)
                      if args.packed and not os.path.isabs(args.packed)
                      else args.packed)
        if args.test_pkl:
            assert args.packed and repr_mode in ('bytes', 'bpe')
            with open(args.test_pkl, 'rb') as f:
                tp = pickle.load(f)
            meta_path = packed_abs + '.meta.json'
            pm = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
            vsz = int(pm.get('vocab_size', 259))
            upb_p = float(pm.get('units_per_byte', 1.0) or 1.0)
            data = ([], [c for _, c in tp['test_short']],
                    [c for _, c in tp['test_long']], vsz)
            meta = {'units_per_byte': upb_p, 'vocab_size': vsz,
                    'raw_bytes_train': pm.get('raw_bytes_train')}
        else:
            data, meta = load_corpus(repr_mode, T, args.max_articles)
        if args.packed:
            assert repr_mode in ('bytes', 'bpe')
            data = ([],) + tuple(data[1:])        # train rows come from the pool
        upb = meta['units_per_byte']
        print(f"\n{'=' * 70}\n[{name}] repr={repr_mode} T={T} d={d} nb={nb} "
              f"V={meta['vocab_size']}")
        print(f"  units/byte {upb:.4f}  ->  "
              f"{T / upb:.0f} bytes of context, "
              f"{args.batch * T / upb:.0f} bytes/step")
        # PER-ARM out_dir. train()'s checkpoint name is built from the
        # config tag, which encodes pe/fold/rot/opt but NOT vocab_size or
        # max_len -- the only two things that differ between these arms.
        # A shared out_dir therefore makes every arm overwrite the last
        # one's checkpoint and results.jsonl. (Observed: the byte run was
        # about to clobber the finished BPE checkpoint.)
        arm_dir = os.path.join(OUT, name)
        os.makedirs(arm_dir, exist_ok=True)
        t0 = time.time()
        # eval_max_len drives ONLY the extrapolation buckets, never the
        # in-length PPL that H1 is computed from -- so capping it cannot
        # affect the study's gate. It is capped because the byte arm's
        # T*4 = 4096 final evaluation was killed on a 16 GB machine after
        # training had already completed (3000/3000 steps, loss 1.95),
        # losing the checkpoint. 2x extrapolation is enough to keep the
        # bucket report meaningful and fits in memory.
        eml = min(T * 4, args.eval_cap)
        recipe = dict(device_kernels(RECIPE.get(name, {}), args.device))
        if args.muon_lr_scale is not None:
            recipe['muon_lr_resume_scale'] = args.muon_lr_scale
        if args.max_lr_scale is not None:
            recipe['max_lr'] = recipe.get('max_lr', 1e-3) * args.max_lr_scale
        if args.grad_clip is not None:
            recipe['grad_clip'] = args.grad_clip
        if args.lr_schedule is not None:
            recipe['lr_schedule'] = args.lr_schedule
        if args.wsd_decay_frac is not None:
            recipe['wsd_decay_frac'] = args.wsd_decay_frac
        if args.milestone_steps:
            recipe['milestone_steps'] = tuple(args.milestone_steps)
        if args.grad_checkpoint is not None:
            recipe['grad_checkpoint'] = args.grad_checkpoint
        if args.accum is not None:
            recipe['accum'] = args.accum
        if args.triton_v3 and args.device == 'cuda':
            recipe['use_triton_v3'] = True
        eff_accum = recipe.get('accum', 1)
        save_every = args.save_every
        if save_every and eff_accum > 1 and save_every % eff_accum != 0:
            save_every = ((save_every + eff_accum - 1) // eff_accum) * eff_accum
        rot_mode = recipe.pop('rot_mode', 'free')
        res = train(
            steps=args.steps, batch=args.batch, max_len=T,
            vocab_size=meta['vocab_size'], d=d, nb=nb,
            num_layers=layers, eval_max_len=eml,
            device=args.device, pe_mode='none', fold_mode='left',
            rot_mode=rot_mode, data=data, seed=args.seed,
            out_dir=arm_dir, tie=False,
            fold_bistable=BIST.get(name, 'off'),
            bist_rank=BIST_RANK.get(name, 0),
            fold_relax={**RELAX, **RELAX_M}.get(name, 'off'),
            level_grad_balance=LGB.get(name, 1.0),
            fold_grade=GRADE.get(name),
            packed_data=packed_abs,
            save_every=save_every, resume=args.resume,
            **recipe)
        mins = (time.time() - t0) / 60

        ppl = res['test_perplexity_in_length']
        nats = math.log(ppl)
        bpb = nats_to_bpb(nats, upb)
        summary[name] = {
            'repr': repr_mode, 'max_len': T, 'd': d, 'nb': nb,
            'vocab_size': meta['vocab_size'], 'params': res['params'],
            'steps': args.steps, 'batch': args.batch,
            'units_per_byte': upb,
            'context_bytes': T / upb,
            'bytes_per_step': args.batch * T / upb,
            'ppl_in_units': ppl, 'nats_per_unit': nats,
            'bpb': bpb, 'minutes': mins,
            'raw_bytes_train': meta['raw_bytes_train'],
            'ckpt_dir': arm_dir, 'config': res.get('config'),
            'fold_bistable': BIST.get(name, 'off'),
            'bist_rank': BIST_RANK.get(name, 0),
            'fold_relax': RELAX.get(name, 'off'),
            'level_grad_balance': LGB.get(name, 1.0),
            'fold_grade': (list(GRADE[name]) if name in GRADE else None),
            'arch': ARCH.get(name),
            'packed': args.packed, 'layers': layers,
            'test_pkl': args.test_pkl,
        }
        write_summary_row(summary_path, name, summary[name])
        if args.pool_test:
            if meta['vocab_size'] != 259:
                print(f"  [{name}] skipping --pool-test (byte vocab 259 only; "
                      f"arm vocab_size={meta['vocab_size']})")
            else:
                from eval_pool import score_arm, test_sets
                pe = score_arm(name, test_sets(args.pool_test, T, args.test_pkl),
                               args.device, T)
                summary[name]['pool_eval'] = pe
                write_summary_row(summary_path, name, summary[name])
                print(f"  [{name}] pool eval BPB: " +
                      "  ".join(f"{k} {v:.4f}" for k, v in pe.items()))
        print(f"  [{name}] PPL/unit {ppl:.2f}  nats/unit {nats:.4f}  "
              f"**BPB {bpb:.4f}**  params {res['params']:,}  "
              f"({mins:.0f} min)")

    print(f"\n{'=' * 70}\nREPRESENTATION STUDY — bits per byte (lower is better)")
    print(f"  {'arm':<12} {'repr':<6} {'params':>11} {'ctx bytes':>10} "
          f"{'PPL/unit':>9} {'BPB':>8}")
    for k, v in sorted(summary.items(), key=lambda kv: kv[1]['bpb']):
        ctx = v.get('context_bytes', v.get('max_len', 0))  # TF rows have
        # max_len, not context_bytes -- the shared repr_summary.json holds
        # both families since the transformer baselines landed in it
        print(f"  {k:<12} {v['repr']:<6} {v['params']:>11,} "
              f"{ctx:>10.0f} {v['ppl_in_units']:>9.2f} "
              f"{v['bpb']:>8.4f}")
    print(f"\n  wrote {summary_path}")
    print("  NOTE: PPL/unit is NOT comparable across representations "
          "(different\n  units); BPB is. Compare byte arms to the BPE arm "
          "at similar params.")


if __name__ == '__main__':
    main()
