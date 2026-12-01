"""One whole DeltaNet decoder layer (mixer + MLP) of a decode step in one NKI kernel.

Fused-kernel step 3c (docs/fused_deltanet_mlp_kernel_plan.md in vllm-neuron-opt). One kernel
per layer, so the weight stream of the layer has one kernel boundary, and the out_proj and
MLP weights can load while the serial mixer chain runs:

    x   = rmsnorm(h) * (1 + ln1)                                        (input_layernorm)
    front end (kernels/dn_front.py): [qkv | z | b | a] = x @ W_in, conv, gates, L2 norms,
        page maps; the new conv window goes straight to the state pages
    recurrence (kernels/deltanet_decode.py, the same arithmetic) on the state pages, in place
    o   = per-head gated RMSNorm of the core output, * silu(z)              (Qwen3_5RMSNormGated)
    h1  = h + all_reduce(o @ W_out)
    x2  = rmsnorm(h1) * (1 + ln2)                                       (post_attention_layernorm)
    h2  = h1 + all_reduce((silu(x2 @ W_gate) * (x2 @ W_up)) @ W_down)

Each op rounds where the torch code rounds (bf16 tensors between ops).

Work split at LNC=2 (core c of the logical rank):
  - mixer: value heads 6c..6c+5 (key heads 2c, 2c+1), from W_in's core block to the gated
    norm, with no data from the other core.
  - out_proj, down: output columns 2560c..; each needs the full input row, so the cores swap
    halves of the gated-norm output and of the MLP activation through shared HBM (barrier).
  - gate, up: intermediate columns 2176c.. of the original weights (no copy).
  - all-reduce over the TP group in the kernel, shared-HBM operands (kernels/fused_ar.py).

The recurrence inputs pass through a small HBM scratch so that the recurrence keeps the
DMA layouts of kernels/deltanet_decode.py.
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

from . import gdr_paged as gdr
from .deltanet_decode import _head_runs
from .dn_front import (
    _R,
    _TAPS,
    conv_segments,
    core_heads,
    geometry,
    _map_rows,
    _transpose_rows,
)

f32, bf16 = nl.float32, nl.bfloat16
# The recurrence defers its state update to the mixer all-reduce from this batch on. (At
# batch 4 the deferred path of the vendored kernel fails to trace; see the dev log.)
_DEFER_MIN = 8
# Timing experiment only (see _all_reduce_cols): QWEN3_5_DN_LAYER_NO_COLLECTIVE=1.
import os as _os

_NO_COLLECTIVE = _os.environ.get("QWEN3_5_DN_LAYER_NO_COLLECTIVE") == "1"
# Timing experiment only: QWEN3_5_DN_LAYER_NO_SWAP=1 skips the two cores' exchanges of y and of the
# MLP activations (each core uses its own half twice: wrong results).
_NO_SWAP = _os.environ.get("QWEN3_5_DN_LAYER_NO_SWAP") == "1"


# All weight loads go to the sync engine's DMA queue, in stream order, and nothing else does:
# the queue then runs ahead of the compute by as many tiles as the pool holds. Every other
# DMA of the kernel goes to the scalar engine's queue (_X).
_W = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
_X = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
# Experiment (QWEN3_5_DN_LAYER_MISC_Q=gpsimd): the other DMAs on the GpSimd queue (software DGE),
# so that the scalar engine does not spend about 1 us per DMA issuing them.
import os as _os0

# Experiment (QWEN3_5_DN_LAYER_VEC=1): copies, scalar ops and memsets on the vector engine.
_VE = nisa.engine.vector if _os0.environ.get("QWEN3_5_DN_LAYER_VEC") == "1" else nisa.engine.unknown

if _os0.environ.get("QWEN3_5_DN_LAYER_MISC_Q") == "gpsimd":
    _X = dict(dge_mode=nisa.dge_mode.swdge)
    gdr.STATE_DMA = dict(dge_mode=nisa.dge_mode.swdge)
# Experiment (QWEN3_5_DN_LAYER_STATE_Q): the recurrence's per-request state DMAs alternate between
# the GpSimd queue and a hardware queue: "mix" the scalar engine's, "mixsync" the sync engine's.
_SQ = _os0.environ.get("QWEN3_5_DN_LAYER_STATE_Q", "")
if _SQ in ("mix", "mixsync"):
    gdr.STATE_DMA = [dict(dge_mode=nisa.dge_mode.swdge),
                     dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar if _SQ == "mix" else nisa.engine.sync)]
_POOL_COLS = 1280  # widest weight tile (out_proj / down groups)


class _WeightStream:
    """Projections whose weight tiles stream through SBUF buffers on the sync queue (see _W).

    A pool's buffers rotate, so a load into a reused buffer waits until the PE has read the
    tile before it; the compiler tracks that with a coarse PE progress semaphore, which in
    this kernel only advances after the whole mixer chain. So each stage gets its own
    buffers: ``proj`` takes the pool it is given, and ``pool(n)`` with ``fresh=True`` gives
    buffers that are never reused (their loads depend on nothing, so they prefetch freely).
    """

    def __init__(self, tag: str):
        self.tag = tag
        self.n = 0

    def pool(self, n: int):
        bufs = [nl.ndarray((_R, _POOL_COLS), dtype=bf16, buffer=nl.sbuf, name=f"{self.tag}{self.n + i}") for i in range(n)]
        self.n += n
        return [bufs, 0]

    @staticmethod
    def tiles_of(KT: int, Nc: int) -> int:
        ng = (Nc + _POOL_COLS - 1) // _POOL_COLS
        return KT * ng

    def proj(self, out_sb, xT, w, c0, Nc, pool):
        """out_sb[n, Nc] (bf16) = x @ w[:, c0:c0 + Nc]; even column groups of at most 1280."""
        _, KT, n = xT.shape
        K = w.shape[0]  # the last K tile is partial when K is not a multiple of 128 (TP16 MLP: 1088)
        bufs = pool[0]
        ng = (Nc + _POOL_COLS - 1) // _POOL_COLS
        gw = ((Nc + ng - 1) // ng + _R - 1) // _R * _R
        for g0 in range(0, Nc, gw):
            g1 = min(Nc, g0 + gw)
            width = g1 - g0
            nb = (width + 511) // 512
            ps = [nl.ndarray((n, 512), dtype=f32, buffer=nl.psum) for _ in range(nb)]
            for kt in range(KT):
                kp = min(_R, K - kt * _R)
                wt = bufs[pool[1] % len(bufs)]
                pool[1] += 1
                nisa.dma_copy(dst=wt[0:kp, 0:width], src=w[kt * _R:kt * _R + kp, c0 + g0:c0 + g1], **_W)
                for b in range(nb):
                    a, e = b * 512, min(width, (b + 1) * 512)
                    nisa.nc_matmul(dst=ps[b][0:n, 0:e - a], stationary=xT[0:kp, kt, 0:n],
                                   moving=wt[0:kp, a:e], accumulate=(kt > 0))
            for b in range(nb):
                a, e = b * 512, min(width, (b + 1) * 512)
                # PSUM -> SBUF copies of the projections: left to the compiler (on the vector engine
                # they compete with the front-end ops, see QWEN3_5_DN_LAYER_VEC)
                nisa.tensor_copy(dst=out_sb[0:n, g0 + a:g0 + e], src=ps[b][0:n, 0:e - a])


def _rmsnorm(dst_bf, h_sb, w_bf, n, H, eps):
    """dst = (x * rsqrt(mean(x^2) + eps) * (1 + w)).to(bf16), float32 math (Qwen3_5RMSNorm)."""
    hf = nl.ndarray((n, H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hf, src=h_sb, engine=_VE)
    sq = nl.ndarray((n, H), dtype=f32, buffer=nl.sbuf)
    ss = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=hf, reduce_op=nl.add, reduce_res=ss)
    var = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=var, data=ss, op0=nl.multiply, operand0=1.0 / H, engine=_VE)
    rn = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=rn, op=nl.rsqrt, data=var, bias=eps)
    nisa.tensor_scalar(dst=hf, data=hf, op0=nl.multiply, operand0=rn, engine=_VE)
    w1 = nl.ndarray((n, H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=w1, src=w_bf, engine=_VE)
    nisa.tensor_scalar(dst=w1, data=w1, op0=nl.add, operand0=1.0, engine=_VE)
    nisa.tensor_tensor(dst=dst_bf, data1=hf, data2=w1, op=nl.multiply)


def _rmsnorm_T(h_rows, w_hbm, n, H, eps):
    """x^T [128, H / 128, n] bf16 = Qwen3_5RMSNorm of the rows h_rows [n, H] @ SBUF, hidden on partitions.

    The input is transposed first, so the norm runs on all 128 partitions (the rows layout
    keeps n partitions busy only). The sum of squares is a free-axis reduction and one matmul
    with a ones [128, 128] matrix, which puts each row's total on every partition (after
    rmsnorm_mx of the Qwen3.8 fork). Rounding as in torch: (x * rsqrt(mean(x^2) + eps)) in
    float32, times (1 + w) in float32, then bf16. Returns the projection input directly.
    """
    KT = H // _R
    hT = _transpose_rows(h_rows, n, H)  # [128, KT, n] bf16, hT[p, t, b] = h[b, 128 t + p]
    sq = nl.ndarray((_R, KT, n), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=hT, data2=hT, op=nl.multiply, engine=nisa.engine.vector)
    part = nl.ndarray((_R, n), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=part, op=nl.add, data=sq.permute((0, 2, 1)), axis=(2,))
    ones = nl.ndarray((_R, _R), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=_VE)
    tot = nl.ndarray((_R, n), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=tot, stationary=ones, moving=part)
    rinv = nl.ndarray((_R, n), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=rinv, op=nl.rsqrt, data=tot, scale=1.0 / H, bias=eps)
    w_bf = nl.ndarray((_R, KT), dtype=bf16, buffer=nl.sbuf)  # w_bf[p, t] = w[128 t + p]
    nisa.dma_copy(dst=w_bf, src=w_hbm.ap(pattern=[[1, _R], [_R, KT]], offset=0), **_X)
    g = nl.ndarray((_R, KT), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=g, src=w_bf, engine=_VE)
    nisa.tensor_scalar(dst=g, data=g, op0=nl.add, operand0=1.0, engine=_VE)
    xs = nl.ndarray((_R, KT, n), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xs, data1=hT, data2=rinv.expand_dim(1).broadcast(1, KT), op=nl.multiply)
    xT = nl.ndarray((_R, KT, n), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xT, data1=xs, data2=g.expand_dim(2).broadcast(2, n), op=nl.multiply)
    return xT


def _all_reduce_cols(part_sb, c, Hc, n, H, rg, tag, dtype, during=None):
    """Return the full [n, H] all-reduce over the TP group of the cores' column halves.

    Core c holds columns c * Hc.. of the rank's partial in ``part_sb`` [n, Hc]. Both cores
    copy their half into one shared source; one collective sums over the ranks. ``during``,
    a callable or None, emits work that does not need the sum (after the collective in
    program order, so the engines do it while the collective runs).
    """
    src = nl.ndarray((n, H), dtype=dtype, buffer=nl.shared_hbm, name=f"{tag}_ar_src")
    dst = nl.ndarray((n, H), dtype=dtype, buffer=nl.shared_hbm, name=f"{tag}_ar_dst")
    nisa.dma_copy(dst=src[0:n, c * Hc:(c + 1) * Hc], src=part_sb, **_X)
    if _NO_COLLECTIVE:  # timing experiment only: a local copy instead of the all-reduce (wrong sums)
        nisa.core_barrier(data=src, cores=(0, 1))
        nisa.dma_copy(dst=dst, src=src, **_X)
    else:
        ncc.all_reduce(dsts=[dst], srcs=[src], op=nl.add, replica_group=rg)
    if during is not None:
        during()
    full = nl.ndarray((n, H), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=full, src=dst, **_X)
    return full


def _swap_halves(half_sb, c, W, n, tag, dtype):
    """The full [n, 2 W] row of the two cores' [n, W] halves (shared HBM + core barrier)."""
    if _NO_SWAP:
        full = nl.ndarray((n, 2 * W), dtype=dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=full[0:n, 0:W], src=half_sb)
        nisa.tensor_copy(dst=full[0:n, W:2 * W], src=half_sb)
        return full
    buf = nl.ndarray((n, 2 * W), dtype=dtype, buffer=nl.shared_hbm, name=f"{tag}_swap")
    nisa.dma_copy(dst=buf[0:n, c * W:(c + 1) * W], src=half_sb, **_X)
    nisa.core_barrier(data=buf, cores=(0, 1))
    full = nl.ndarray((n, 2 * W), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=full, src=buf, **_X)
    return full


def _layer_body(
    c, n_prgs, h_sb, ln1_w, ln2_w, w_in, conv_w, a_log, dt_bias, norm_w, w_out, w_gate, w_up, w_down,
    state_a, state_b, oh, oh_t, keep, pages, rg, eps, vec_outer, ws, in_pool, out_pool, mlp_pool, tag, debug=0,
    heads=None, rec_row0=-1,
):
    """One decoder layer on the rows ``h_sb`` [n, H] bf16 @ SBUF; returns the next rows [n, H] @ SBUF.

    The weight stream ``ws`` and its pools are the kernel's, shared by the layers of one call,
    so the loads of the next layer follow those of this layer on the sync queue. ``tag`` names
    this layer's shared-HBM buffers.
    """
    n, H = h_sb.shape
    npg = oh.shape[0]
    P, rows, _ = state_a.shape
    # this core's heads (dn_front.core_heads): TP=4 2 key / 6 value heads per core; TP=16 the
    # rank's one key head shared and 2 + 1 value heads
    KHr, VHr = heads
    _KH, _k0, _VH, h0 = core_heads(KHr, VHr, c, n_prgs)
    _geo = geometry(_KH, _VH)
    _CH, _Z0, _B0, _A0 = _geo["CH"], _geo["Z0"], _geo["B0"], _geo["A0"]
    _CHS = conv_w.shape[1] // n_prgs  # the stride of a core's conv taps (the widest core's CH)
    _BLOCK = w_in.shape[1] // n_prgs
    _segs = conv_segments(KHr, _KH, _k0, _VH, h0)
    shared_k = KHr < n_prgs  # every core reads the shared key heads; core 0 writes their window
    HV = VHr
    conv_dim = (2 * KHr + VHr) * _R
    crow = _TAPS * conv_dim // _R
    I = w_gate.shape[1]
    Ic = I // n_prgs
    Hc = H // n_prgs
    VD = HV * _R  # value_dim

    # ======================= recurrent state of every request (early) =======================
    # The recurrence (kernels/gdr_paged.py) addresses each request's page through a register.
    # Its state loads come first in the scalar queue's program order, so they run during the
    # input projection and do not wait for the conv window writes below.
    runs = _head_runs(h0, h0 + _VH, crow if rec_row0 < 0 else rec_row0, rows)
    early = gdr.early_state(state_a, state_b, runs, pages, _VH, _R) if gdr.early_state_fits(n, _VH) else None

    # ======================= small operands =======================
    oh_sb = nl.ndarray((npg, n), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=oh_sb, src=oh, **_X)
    oht_sb = nl.ndarray((n, npg), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=oht_sb, src=oh_t, **_X)
    keep_sb = nl.ndarray((npg, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=keep_sb, src=keep, **_X)
    cw_bf = nl.ndarray((n, 4, _CH), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=cw_bf, src=conv_w.ap(pattern=[[0, n], [conv_w.shape[1], 4], [1, _CH]], offset=c * _CHS), **_X)
    alog_sb = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=alog_sb, src=a_log.ap(pattern=[[0, n], [1, _VH]], offset=h0), **_X)
    dtb_sb = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=dtb_sb, src=dt_bias.ap(pattern=[[0, n], [1, _VH]], offset=h0), **_X)
    nw = nl.ndarray((n, _R), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=nw, src=norm_w.ap(pattern=[[0, n], [1, _R]], offset=0), **_X)

    # ======================= input norm + projection =======================
    xT = _rmsnorm_T(h_sb, ln1_w, n, H, eps)
    proj = nl.ndarray((n, _BLOCK), dtype=bf16, buffer=nl.sbuf)
    ws.proj(proj, xT, w_in, c * _BLOCK, _BLOCK, in_pool)

    # ======================= gates and silu(z) first (ACT table order) =======================
    # Each sigmoid, softplus, exp, silu and rsqrt needs its own ACT table (about 1.3 us per load).
    # The gates and silu(z) need only the projection, so they come first, in the order sigmoid,
    # softplus, exp, then silu (with the conv's silu next); the squares run on the vector engine
    # and the rsqrts come last (as in the Qwen3.8 fork's gdn_decode_layer).
    bfl = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bfl, src=proj[0:n, _B0:_B0 + _VH], engine=_VE)
    beta = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=beta, op=nl.sigmoid, data=bfl)
    af = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=af, src=proj[0:n, _A0:_A0 + _VH], engine=_VE)
    nisa.tensor_tensor(dst=af, data1=af, data2=dtb_sb, op=nl.add)
    sp = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sp, op=nl.softplus, data=af)
    ea = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=ea, op=nl.exp, data=alog_sb)
    g = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=g, data=ea, op0=nl.multiply, operand0=-1.0, op1=nl.multiply, operand1=sp)
    eg = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=eg, op=nl.exp, data=g)
    N_cols = _VH * n
    zT = nl.ndarray((_R, N_cols), dtype=f32, buffer=nl.sbuf)
    for vh in range(_VH):
        tp = nl.ndarray((_R, n), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=proj[0:n, _Z0 + vh * _R:_Z0 + (vh + 1) * _R])
        nisa.activation(dst=zT[0:_R, vh * n:(vh + 1) * n], op=nl.silu, data=tp)

    # ======================= conv window of each page / request =======================
    win = nl.ndarray((npg, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    for t in range(_TAPS):
        for col, row0, nr in _segs:
            nisa.dma_copy(
                dst=win[0:npg, t * _CH + col:t * _CH + col + nr * _R],
                src=state_a.ap(pattern=[[rows * _R, npg], [1, nr * _R]],
                               offset=(rows + t * conv_dim // _R + row0) * _R), **_X,
            )
    prev = nl.ndarray((n, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    _map_rows(prev, oh_sb, win, n, _TAPS * _CH)

    # ======================= conv + silu (bf16 op by op) =======================
    prev_bf = nl.ndarray((n, _TAPS * _CH), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=prev_bf, src=prev, engine=_VE)
    mixed = nl.ndarray((n, _CH), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mixed, data1=prev_bf[0:n, 0:_CH], data2=cw_bf[0:n, 0, 0:_CH], op=nl.multiply)
    term = nl.ndarray((n, _CH), dtype=bf16, buffer=nl.sbuf)
    for t in range(1, _TAPS):
        nisa.tensor_tensor(dst=term, data1=prev_bf[0:n, t * _CH:(t + 1) * _CH], data2=cw_bf[0:n, t, 0:_CH],
                           op=nl.multiply)
        nisa.tensor_tensor(dst=mixed, data1=mixed, data2=term, op=nl.add)
    nisa.tensor_tensor(dst=term, data1=proj[0:n, 0:_CH], data2=cw_bf[0:n, _TAPS, 0:_CH], op=nl.multiply)
    nisa.tensor_tensor(dst=mixed, data1=mixed, data2=term, op=nl.add)
    act = nl.ndarray((n, _CH), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=act, op=nl.silu, data=mixed)
    actf = nl.ndarray((n, _CH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=actf, src=act, engine=_VE)

    # new conv window -> pages (this core's channels), before the recurrence reads the pages
    neww = nl.ndarray((n, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=neww[0:n, 0:(_TAPS - 1) * _CH], src=prev[0:n, _CH:_TAPS * _CH], engine=_VE)
    nisa.tensor_copy(dst=neww[0:n, (_TAPS - 1) * _CH:_TAPS * _CH], src=proj[0:n, 0:_CH], engine=_VE)
    newp = nl.ndarray((npg, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    _map_rows(newp, oht_sb, neww, npg, _TAPS * _CH)
    kept = nl.ndarray((npg, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=kept, data=win, op0=nl.multiply, operand0=keep_sb, engine=_VE)
    nisa.tensor_tensor(dst=newp, data1=newp, data2=kept, op=nl.add)
    for t in range(_TAPS):
        for col, row0, nr in (_segs if not (shared_k and c > 0) else _segs[2:]):
            r0 = t * conv_dim // _R + row0
            nisa.dma_copy(
                dst=state_a.ap(pattern=[[rows * _R, npg], [1, nr * _R]], offset=(rows + r0) * _R),
                src=newp[0:npg, t * _CH + col:t * _CH + col + nr * _R], **_X,
            )

    # ======================= q, k (per key head), v, beta, e^g: request order =======================
    qn = nl.ndarray((n, _KH * _R), dtype=f32, buffer=nl.sbuf)
    kn = nl.ndarray((n, _KH * _R), dtype=f32, buffer=nl.sbuf)
    # sums of squares of q and k per key head (vector engine), then one rsqrt for all of them
    ss_qk = nl.ndarray((n, 2 * _KH), dtype=f32, buffer=nl.sbuf)
    for i, base in enumerate((0, _KH * _R)):
        for kh in range(_KH):
            seg = actf[0:n, base + kh * _R:base + (kh + 1) * _R]
            sq = nl.ndarray((n, _R), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=sq, data1=seg, data2=seg, op=nl.multiply, engine=nisa.engine.vector)
            nisa.tensor_reduce(dst=ss_qk[0:n, i * _KH + kh:i * _KH + kh + 1], op=nl.add, data=sq, axis=(1,))
    rn_qk = nl.ndarray((n, 2 * _KH), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=rn_qk, op=nl.rsqrt, data=ss_qk, bias=1e-6)
    for i, (dst, base, scale) in enumerate(((qn, 0, _R ** -0.5), (kn, _KH * _R, None))):
        for kh in range(_KH):
            seg = actf[0:n, base + kh * _R:base + (kh + 1) * _R]
            out_k = dst[0:n, kh * _R:(kh + 1) * _R]
            nisa.tensor_scalar(dst=out_k, data=seg, op0=nl.multiply, operand0=rn_qk[0:n, i * _KH + kh:i * _KH + kh + 1],
                               engine=_VE)
            if scale is not None:
                nisa.tensor_scalar(dst=out_k, data=out_k, op0=nl.multiply, operand0=scale, engine=_VE)
    vsl = nl.ndarray((n, _VH * _R), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vsl, src=actf[0:n, 2 * _KH * _R:_CH], engine=_VE)

    # ======================= recurrence (kernels/gdr_paged.py, key-major) =======================
    # o_cols[v, h * n + b]: the output of request b, value head h. With ``deferred`` the call
    # computes o only; the state update runs during the mixer all-reduce below.
    F = _VH * _R
    o_cols = nl.ndarray((_R, _VH * n), dtype=f32, buffer=nl.sbuf)
    deferred = [] if n >= _DEFER_MIN else None
    gdr.gated_delta_rule_paged(o_cols, qn, kn, vsl, beta, eg, state_a, state_b, runs, pages, _KH,
                               key_major=True, early=early, deferred=deferred)

    # ======================= gated RMSNorm, V on partitions =======================
    # y^T[v, h, b] = (norm_w * (o * rsqrt(mean_v(o^2) + eps)).to(bf16)) * silu(z): the torch
    # rounding points of Qwen3_5GatedDeltaNet._output. The mean over v is a ones matmul.
    N_cols = _VH * n
    nw_col = nl.ndarray((_R, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=nw_col, src=norm_w.ap(pattern=[[1, _R], [1, 1]], offset=0), **_X)
    nw_f = nl.ndarray((_R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nw_f, src=nw_col, engine=_VE)
    ones_col = nl.ndarray((_R, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_col, value=1.0, engine=_VE)
    ones_row = nl.ndarray((1, _R), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0, engine=_VE)
    o_sq = nl.ndarray((_R, N_cols), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=o_sq, data1=o_cols, data2=o_cols, op=nl.multiply)
    rr = nl.ndarray((1, N_cols), dtype=f32, buffer=nl.sbuf)
    for c0 in range(0, N_cols, 512):
        cw_ = min(512, N_cols - c0)
        ss_ps = nl.ndarray((1, 512), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ss_ps[0:1, 0:cw_], stationary=ones_col, moving=o_sq[0:_R, c0:c0 + cw_])
        nisa.activation(dst=rr[0:1, c0:c0 + cw_], op=nl.rsqrt, data=ss_ps[0:1, 0:cw_], scale=1.0 / _R, bias=eps)
    rr_b = nl.ndarray((_R, N_cols), dtype=f32, buffer=nl.sbuf)
    for c0 in range(0, N_cols, 512):
        cw_ = min(512, N_cols - c0)
        bc_ps = nl.ndarray((_R, 512), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=bc_ps[0:_R, 0:cw_], stationary=ones_row, moving=rr[0:1, c0:c0 + cw_])
        nisa.tensor_copy(dst=rr_b[0:_R, c0:c0 + cw_], src=bc_ps[0:_R, 0:cw_], engine=_VE)
    t_bf = nl.ndarray((_R, N_cols), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=t_bf, data1=o_cols, data2=rr_b, op=nl.multiply)
    t2 = nl.ndarray((_R, N_cols), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=t2, data=t_bf, op0=nl.multiply, operand0=nw_f, engine=_VE)
    yT_half = nl.ndarray((_R, _VH, n), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=yT_half.reshape((_R, N_cols)), data1=t2, data2=zT, op=nl.multiply)

    # ======================= out_proj + all-reduce + residual =======================
    # the two cores' y^T halves -> the out_proj input [128, 12, n] (no transposes)
    yT = nl.ndarray((_R, HV, n), dtype=bf16, buffer=nl.sbuf)
    if _NO_SWAP:
        for j in range(0, HV, _VH):
            w_ = min(_VH, HV - j)
            nisa.tensor_copy(dst=yT[0:_R, j:j + w_, 0:n], src=yT_half[0:_R, 0:w_, 0:n])
    else:
        ybuf = nl.ndarray((_R, HV, n), dtype=bf16, buffer=nl.shared_hbm, name=f"{tag}_y_swap")
        nisa.dma_copy(dst=ybuf[0:_R, h0:h0 + _VH, 0:n], src=yT_half, **_X)
        nisa.core_barrier(data=ybuf, cores=(0, 1))
        nisa.dma_copy(dst=yT, src=ybuf, **_X)
    o_part = nl.ndarray((n, Hc), dtype=bf16, buffer=nl.sbuf)
    ws.proj(o_part, yT, w_out, c * Hc, Hc, out_pool)

    def _state_update():
        for finish, _ in deferred or []:
            finish()

    mix = _all_reduce_cols(o_part, c, Hc, n, H, rg, f"{tag}_mix", bf16, during=_state_update)
    for _, writes in deferred or []:
        writes(mix)
    h1 = nl.ndarray((n, H), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=h1, data1=h_sb, data2=mix, op=nl.add)

    if debug == 1:  # h1, the residual after the mixer
        return h1
    # the residual of the MLP block in its own named buffer (a TP16 run lost the plain tile to
    # a reuse of its SBUF during the MLP)
    h1_keep = nl.ndarray((n, H), dtype=bf16, buffer=nl.sbuf, name=f"{tag}_h1")
    nisa.tensor_copy(dst=h1_keep, src=h1, engine=_VE)

    # ======================= MLP =======================
    x2T = _rmsnorm_T(h1, ln2_w, n, H, eps)
    gate = nl.ndarray((n, Ic), dtype=bf16, buffer=nl.sbuf)
    ws.proj(gate, x2T, w_gate, c * Ic, Ic, mlp_pool)
    up = nl.ndarray((n, Ic), dtype=bf16, buffer=nl.sbuf)
    ws.proj(up, x2T, w_up, c * Ic, Ic, mlp_pool)
    sg = nl.ndarray((n, Ic), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.silu, data=gate)
    m_half = nl.ndarray((n, Ic), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=m_half, data1=sg, data2=up, op=nl.multiply)
    m_full = _swap_halves(m_half, c, Ic, n, f"{tag}_m", bf16)
    mT = _transpose_rows(m_full, n, I)
    d_part = nl.ndarray((n, Hc), dtype=bf16, buffer=nl.sbuf)
    ws.proj(d_part, mT, w_down, c * Hc, Hc, mlp_pool)
    mlp = _all_reduce_cols(d_part, c, Hc, n, H, rg, f"{tag}_mlp", bf16)
    if debug == 4:  # the MLP output (all-reduced, before the residual)
        return mlp
    if debug == 5:  # h1 itself, after the MLP
        return h1
    if debug == 6:  # its copy, after the MLP
        return h1_keep
    h2 = nl.ndarray((n, H), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=h2, data1=h1_keep, data2=mlp, op=nl.add)
    return h2




# Per-layer tensors of _dn_layers_kernel, in order (suffix _0, _1, _2 for the layers of one call).
LAYER_ARGS = ('ln1_w', 'ln2_w', 'w_in', 'conv_w', 'a_log', 'dt_bias', 'norm_w', 'w_out', 'w_gate', 'w_up', 'w_down', 'state_a', 'state_b', 'oh', 'oh_t', 'keep', 'pages')
MAX_LAYERS = 3


@nki.jit
def _dn_layers_kernel(
    h,
    ln1_w_0, ln2_w_0, w_in_0, conv_w_0, a_log_0, dt_bias_0, norm_w_0, w_out_0, w_gate_0, w_up_0, w_down_0, state_a_0, state_b_0, oh_0, oh_t_0, keep_0, pages_0,
    ln1_w_1=None, ln2_w_1=None, w_in_1=None, conv_w_1=None, a_log_1=None, dt_bias_1=None, norm_w_1=None, w_out_1=None, w_gate_1=None, w_up_1=None, w_down_1=None, state_a_1=None, state_b_1=None, oh_1=None, oh_t_1=None, keep_1=None, pages_1=None,
    ln1_w_2=None, ln2_w_2=None, w_in_2=None, conv_w_2=None, a_log_2=None, dt_bias_2=None, norm_w_2=None, w_out_2=None, w_gate_2=None, w_up_2=None, w_down_2=None, state_a_2=None, state_b_2=None, oh_2=None, oh_t_2=None, keep_2=None, pages_2=None,
    replica_groups: tuple = (), eps: float = 1e-6, vec_outer: int = 0, debug: int = 0, nbuf_in: int = 12, nbuf_mlp: int = 20,
    heads: tuple = (4, 12), rec_row0: int = -1,
):
    """Up to three consecutive DeltaNet decoder layers of a decode step (see the module docstring).

    Args:
        h: [n, H] bf16, the input of the first layer (residual stream).
        <name>_<i>: the tensors of layer i (None past the last layer):
            ln1_w, ln2_w: [1, H] bf16, input_layernorm / post_attention_layernorm weights.
            w_in: [H, 2 * 2304] bf16 (dn_front.build_front_weights); conv_w [4, 2 * 1280] bf16.
            a_log, dt_bias: [1, 12] float32. norm_w: [1, 128] bf16 (gated norm weight).
            w_out: [1536, H] bf16. w_gate, w_up: [H, I] bf16. w_down: [I, H] bf16 (I = 4352).
            state_a, state_b: [P, rows, 128] float32 state page halves (updated in place).
            oh [Np, n], oh_t [n, Np], keep [Np, 1]: float32, as in dn_front.
            pages: [n, 2] int32, read / write page of each request (out of range: none).

    Returns:
        the last layer's output [n, H] bf16, and each layer's state_a, state_b.
    """
    _, n_prgs, c = get_verified_program_sharding_info("dn_layer", (0, 1), 2)
    n, H = h.shape
    rg = ReplicaGroup([list(replica_groups)])
    layers = []
    for t in ((ln1_w_0, ln2_w_0, w_in_0, conv_w_0, a_log_0, dt_bias_0, norm_w_0, w_out_0, w_gate_0, w_up_0, w_down_0, state_a_0, state_b_0, oh_0, oh_t_0, keep_0, pages_0), (ln1_w_1, ln2_w_1, w_in_1, conv_w_1, a_log_1, dt_bias_1, norm_w_1, w_out_1, w_gate_1, w_up_1, w_down_1, state_a_1, state_b_1, oh_1, oh_t_1, keep_1, pages_1), (ln1_w_2, ln2_w_2, w_in_2, conv_w_2, a_log_2, dt_bias_2, norm_w_2, w_out_2, w_gate_2, w_up_2, w_down_2, state_a_2, state_b_2, oh_2, oh_t_2, keep_2, pages_2)):
        if t[0] is not None:
            layers.append(t)
    Hc = H // n_prgs
    VD = layers[0][4].shape[1] * _R  # value_dim of the rank: a_log [1, value heads]
    ws = _WeightStream("w")
    in_pool = ws.pool(nbuf_in)
    out_pool = ws.pool(_WeightStream.tiles_of(VD // _R, Hc))  # one buffer per out_proj tile
    # nbuf_mlp == 0: the in_proj and MLP tiles share one rotating pool in stream order, so the
    # next layer's in_proj loads can use every buffer that this layer's MLP has finished with
    mlp_pool = ws.pool(nbuf_mlp) if nbuf_mlp else in_pool

    h_sb = nl.ndarray((n, H), dtype=h.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=h_sb, src=h, **_X)
    for li, t in enumerate(layers):
        h_sb = _layer_body(c, n_prgs, h_sb, *t, rg, eps, vec_outer, ws, in_pool, out_pool, mlp_pool, f"L{li}",
                           debug=debug, heads=tuple(heads), rec_row0=rec_row0)
    out = nl.ndarray((n, H), dtype=h.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out[0:n, c * Hc:(c + 1) * Hc], src=h_sb[0:n, c * Hc:(c + 1) * Hc], **_X)
    states = []
    for t in layers:
        states += [t[11], t[12]]
    return (out, *states)


_wrapped = wrap_nki(_dn_layers_kernel)


def dn_layers_step(h, layers: list, ranks: tuple, eps: float, vec_outer: bool = False, debug: int = 0,
                   nbuf_in: int = 12, nbuf_mlp: int = 20, heads: tuple | None = None, rec_row0: int = -1):
    """Run up to MAX_LAYERS consecutive DeltaNet layers of a decode step in one kernel call.

    ``layers``: one dict per layer with the LAYER_ARGS names (``oh_t`` may be omitted).
    Returns the last layer's output [n, H].
    """
    assert 1 <= len(layers) <= MAX_LAYERS
    if heads is None:  # the rank's (key, value) heads; inferred for an even split (TP 4 / 8)
        VHr = layers[0]["a_log"].shape[1]
        heads = ((layers[0]["conv_w"].shape[1] // _R - VHr) // 2, VHr)
    kw = {}
    for i, lay in enumerate(layers):
        lay = dict(lay)
        lay.setdefault("oh_t", lay["oh"].t().contiguous())
        for name in LAYER_ARGS:
            t = lay[name]
            kw[f"{name}_{i}"] = t.contiguous() if name in ("oh", "oh_t", "keep", "pages") else t
    outs = _wrapped[2](h=h.contiguous(), **kw, replica_groups=ranks, eps=float(eps), vec_outer=int(vec_outer),
                       debug=int(debug), nbuf_in=int(nbuf_in), nbuf_mlp=int(nbuf_mlp),
                       heads=(int(heads[0]), int(heads[1])), rec_row0=int(rec_row0))
    return outs[0]


def dn_layer_step(h, ln1_w, ln2_w, w_in, conv_w, a_log, dt_bias, norm_w, w_out, w_gate, w_up, w_down,
                  state_a, state_b, oh, keep, pages, ranks: tuple, eps: float, vec_outer: bool = False, debug: int = 0,
                  nbuf_in: int = 12, nbuf_mlp: int = 20, heads: tuple | None = None, rec_row0: int = -1):
    """One DeltaNet decoder layer of a decode step (dn_layers_step with one layer). Returns h2 [n, H]."""
    lay = dict(ln1_w=ln1_w, ln2_w=ln2_w, w_in=w_in, conv_w=conv_w, a_log=a_log, dt_bias=dt_bias, norm_w=norm_w,
               w_out=w_out, w_gate=w_gate, w_up=w_up, w_down=w_down, state_a=state_a, state_b=state_b, oh=oh,
               keep=keep, pages=pages)
    return dn_layers_step(h, [lay], ranks, eps, vec_outer, debug, nbuf_in, nbuf_mlp, heads, rec_row0)
