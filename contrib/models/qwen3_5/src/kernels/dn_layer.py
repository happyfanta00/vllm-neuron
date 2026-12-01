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

from .deltanet_decode import _head_runs
from .dn_front import (
    _A0,
    _B0,
    _BLOCK,
    _CH,
    _KH,
    _R,
    _TAPS,
    _VH,
    _Z0,
    _conv_segments,
    _map_rows,
    _transpose_rows,
)

f32, bf16 = nl.float32, nl.bfloat16


# All weight loads go to the sync engine's DMA queue, in stream order, and nothing else does:
# the queue then runs ahead of the compute by as many tiles as the pool holds. Every other
# DMA of the kernel goes to the scalar engine's queue (_X).
_W = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
_X = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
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
        bufs = pool[0]
        ng = (Nc + _POOL_COLS - 1) // _POOL_COLS
        gw = ((Nc + ng - 1) // ng + _R - 1) // _R * _R
        for g0 in range(0, Nc, gw):
            g1 = min(Nc, g0 + gw)
            width = g1 - g0
            nb = (width + 511) // 512
            ps = [nl.ndarray((n, 512), dtype=f32, buffer=nl.psum) for _ in range(nb)]
            for kt in range(KT):
                wt = bufs[pool[1] % len(bufs)]
                pool[1] += 1
                nisa.dma_copy(dst=wt[0:_R, 0:width], src=w[kt * _R:(kt + 1) * _R, c0 + g0:c0 + g1], **_W)
                for b in range(nb):
                    a, e = b * 512, min(width, (b + 1) * 512)
                    nisa.nc_matmul(dst=ps[b][0:n, 0:e - a], stationary=xT[0:_R, kt, 0:n],
                                   moving=wt[0:_R, a:e], accumulate=(kt > 0))
            for b in range(nb):
                a, e = b * 512, min(width, (b + 1) * 512)
                nisa.tensor_copy(dst=out_sb[0:n, g0 + a:g0 + e], src=ps[b][0:n, 0:e - a])


def _rmsnorm(dst_bf, h_sb, w_bf, n, H, eps):
    """dst = (x * rsqrt(mean(x^2) + eps) * (1 + w)).to(bf16), float32 math (Qwen3_5RMSNorm)."""
    hf = nl.ndarray((n, H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=hf, src=h_sb)
    sq = nl.ndarray((n, H), dtype=f32, buffer=nl.sbuf)
    ss = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=hf, reduce_op=nl.add, reduce_res=ss)
    var = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=var, data=ss, op0=nl.multiply, operand0=1.0 / H)
    rn = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=rn, op=nl.rsqrt, data=var, bias=eps)
    nisa.tensor_scalar(dst=hf, data=hf, op0=nl.multiply, operand0=rn)
    w1 = nl.ndarray((n, H), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=w1, src=w_bf)
    nisa.tensor_scalar(dst=w1, data=w1, op0=nl.add, operand0=1.0)
    nisa.tensor_tensor(dst=dst_bf, data1=hf, data2=w1, op=nl.multiply)


def _all_reduce_cols(part_sb, c, Hc, n, H, rg, tag, dtype):
    """Return the full [n, H] all-reduce over the TP group of the cores' column halves.

    Core c holds columns c * Hc.. of the rank's partial in ``part_sb`` [n, Hc]. Both cores
    copy their half into one shared source; one collective sums over the ranks.
    """
    src = nl.ndarray((n, H), dtype=dtype, buffer=nl.shared_hbm, name=f"{tag}_ar_src")
    dst = nl.ndarray((n, H), dtype=dtype, buffer=nl.shared_hbm, name=f"{tag}_ar_dst")
    nisa.dma_copy(dst=src[0:n, c * Hc:(c + 1) * Hc], src=part_sb, **_X)
    ncc.all_reduce(dsts=[dst], srcs=[src], op=nl.add, replica_group=rg)
    full = nl.ndarray((n, H), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=full, src=dst, **_X)
    return full


def _swap_halves(half_sb, c, W, n, tag, dtype):
    """The full [n, 2 W] row of the two cores' [n, W] halves (shared HBM + core barrier)."""
    buf = nl.ndarray((n, 2 * W), dtype=dtype, buffer=nl.shared_hbm, name=f"{tag}_swap")
    nisa.dma_copy(dst=buf[0:n, c * W:(c + 1) * W], src=half_sb, **_X)
    nisa.core_barrier(data=buf, cores=(0, 1))
    full = nl.ndarray((n, 2 * W), dtype=dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=full, src=buf, **_X)
    return full


@nki.jit
def _dn_layer_kernel(
    h, ln1_w, ln2_w, w_in, conv_w, a_log, dt_bias, norm_w, w_out, w_gate, w_up, w_down,
    state_a, state_b, oh, oh_t, keep, replica_groups: tuple, eps: float, vec_outer: int, debug: int = 0, nbuf_in: int = 12, nbuf_mlp: int = 20,
):
    """See the module docstring.

    Args:
        h: [n, H] bf16, the layer input (residual stream).
        ln1_w, ln2_w: [1, H] bf16, input_layernorm / post_attention_layernorm weights.
        w_in: [H, 2 * 2304] bf16 (dn_front.build_front_weights); conv_w [4, 2 * 1280] bf16.
        a_log, dt_bias: [1, 12] float32. norm_w: [1, 128] bf16 (gated norm weight).
        w_out: [1536, H] bf16. w_gate, w_up: [H, I] bf16. w_down: [I, H] bf16 (I = 4352).
        state_a, state_b: [P, rows, 128] float32 state page halves (updated in place).
        oh [Np, n], oh_t [n, Np], keep [Np, 1]: float32, as in dn_front.

    Returns:
        h2 [n, H] bf16, and state_a, state_b.
    """
    _, n_prgs, c = get_verified_program_sharding_info("dn_layer", (0, 1), 2)
    n, H = h.shape
    npg = oh.shape[0]
    P, rows, _ = state_a.shape
    HV = n_prgs * _VH
    conv_dim = n_prgs * _CH
    crow = _TAPS * conv_dim // _R
    I = w_gate.shape[1]
    Ic = I // n_prgs
    Hc = H // n_prgs
    VD = HV * _R  # value_dim 1536
    rg = ReplicaGroup([list(replica_groups)])
    nbh = npg * _VH
    h0 = c * _VH

    out = nl.ndarray((n, H), dtype=h.dtype, buffer=nl.shared_hbm)

    # ======================= small operands =======================
    oh_sb = nl.ndarray((npg, n), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=oh_sb, src=oh, **_X)
    oht_sb = nl.ndarray((n, npg), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=oht_sb, src=oh_t, **_X)
    keep_sb = nl.ndarray((npg, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=keep_sb, src=keep, **_X)
    cw_bf = nl.ndarray((n, 4, _CH), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=cw_bf, src=conv_w.ap(pattern=[[0, n], [conv_dim, 4], [1, _CH]], offset=c * _CH), **_X)
    alog_sb = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=alog_sb, src=a_log.ap(pattern=[[0, n], [1, _VH]], offset=c * _VH), **_X)
    dtb_sb = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=dtb_sb, src=dt_bias.ap(pattern=[[0, n], [1, _VH]], offset=c * _VH), **_X)
    ln1 = nl.ndarray((n, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=ln1, src=ln1_w.ap(pattern=[[0, n], [1, H]], offset=0), **_X)
    ln2 = nl.ndarray((n, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=ln2, src=ln2_w.ap(pattern=[[0, n], [1, H]], offset=0), **_X)
    nw = nl.ndarray((n, _R), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=nw, src=norm_w.ap(pattern=[[0, n], [1, _R]], offset=0), **_X)

    # ======================= input norm + projection =======================
    h_sb = nl.ndarray((n, H), dtype=h.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=h_sb, src=h, **_X)
    xn = nl.ndarray((n, H), dtype=bf16, buffer=nl.sbuf)
    _rmsnorm(xn, h_sb, ln1, n, H, eps)
    xT = _transpose_rows(xn, n, H)
    proj = nl.ndarray((n, _BLOCK), dtype=bf16, buffer=nl.sbuf)
    ws = _WeightStream("w")
    in_pool = ws.pool(nbuf_in)
    out_pool = ws.pool(_WeightStream.tiles_of(VD // _R, Hc))  # one buffer per out_proj tile: no reuse
    mlp_pool = ws.pool(nbuf_mlp)
    ws.proj(proj, xT, w_in, c * _BLOCK, _BLOCK, in_pool)

    # ======================= conv window of each page / request =======================
    win = nl.ndarray((npg, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    for t in range(_TAPS):
        for col, row0, nr in _conv_segments(c):
            nisa.dma_copy(
                dst=win[0:npg, t * _CH + col:t * _CH + col + nr * _R],
                src=state_a.ap(pattern=[[rows * _R, npg], [1, nr * _R]],
                               offset=(rows + t * conv_dim // _R + row0) * _R), **_X,
            )
    prev = nl.ndarray((n, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    _map_rows(prev, oh_sb, win, n, _TAPS * _CH)

    # ======================= conv + silu (bf16 op by op) =======================
    prev_bf = nl.ndarray((n, _TAPS * _CH), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=prev_bf, src=prev)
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
    nisa.tensor_copy(dst=actf, src=act)

    # new conv window -> pages (this core's channels), before the recurrence reads the pages
    neww = nl.ndarray((n, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=neww[0:n, 0:(_TAPS - 1) * _CH], src=prev[0:n, _CH:_TAPS * _CH])
    nisa.tensor_copy(dst=neww[0:n, (_TAPS - 1) * _CH:_TAPS * _CH], src=proj[0:n, 0:_CH])
    newp = nl.ndarray((npg, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    _map_rows(newp, oht_sb, neww, npg, _TAPS * _CH)
    kept = nl.ndarray((npg, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=kept, data=win, op0=nl.multiply, operand0=keep_sb)
    nisa.tensor_tensor(dst=newp, data1=newp, data2=kept, op=nl.add)
    for t in range(_TAPS):
        for col, row0, nr in _conv_segments(c):
            r0 = t * conv_dim // _R + row0
            nisa.dma_copy(
                dst=state_a.ap(pattern=[[rows * _R, npg], [1, nr * _R]], offset=(rows + r0) * _R),
                src=newp[0:npg, t * _CH + col:t * _CH + col + nr * _R], **_X,
            )

    # ======================= q, k, v, beta, e^g in page order -> scratch =======================
    qx = nl.ndarray((n, _VH * _R), dtype=f32, buffer=nl.sbuf)
    kx = nl.ndarray((n, _VH * _R), dtype=f32, buffer=nl.sbuf)
    for dst, base, scale in ((qx, 0, _R ** -0.5), (kx, _KH * _R, None)):
        for kh in range(_KH):
            seg = actf[0:n, base + kh * _R:base + (kh + 1) * _R]
            sq = nl.ndarray((n, _R), dtype=f32, buffer=nl.sbuf)
            ss = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
            nisa.activation_reduce(dst=sq, op=nl.square, data=seg, reduce_op=nl.add, reduce_res=ss)
            rn = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=rn, op=nl.rsqrt, data=ss, bias=1e-6)
            normed = nl.ndarray((n, _R), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=normed, data=seg, op0=nl.multiply, operand0=rn)
            if scale is not None:
                nisa.tensor_scalar(dst=normed, data=normed, op0=nl.multiply, operand0=scale)
            for j in range(3):
                vh = kh * 3 + j
                nisa.tensor_copy(dst=dst[0:n, vh * _R:(vh + 1) * _R], src=normed)
    bfl = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bfl, src=proj[0:n, _B0:_B0 + _VH])
    beta = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=beta, op=nl.sigmoid, data=bfl)
    af = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=af, src=proj[0:n, _A0:_A0 + _VH])
    nisa.tensor_tensor(dst=af, data1=af, data2=dtb_sb, op=nl.add)
    sp = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sp, op=nl.softplus, data=af)
    ea = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=ea, op=nl.exp, data=alog_sb)
    g = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=g, data=ea, op0=nl.multiply, operand0=-1.0, op1=nl.multiply, operand1=sp)
    eg = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=eg, op=nl.exp, data=g)
    bx = nl.ndarray((n, _VH * _R), dtype=f32, buffer=nl.sbuf)
    for vh in range(_VH):
        nisa.memset(dst=bx[0:n, vh * _R:(vh + 1) * _R], value=0.0)
        nisa.tensor_scalar(dst=bx[0:n, vh * _R:(vh + 1) * _R], data=bx[0:n, vh * _R:(vh + 1) * _R],
                           op0=nl.add, operand0=beta[0:n, vh:vh + 1])
    vsl = nl.ndarray((n, _VH * _R), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=vsl, src=actf[0:n, 2 * _KH * _R:_CH])

    scr = {}
    for name, src in (("q", qx), ("k", kx), ("v", vsl), ("b", bx)):
        pg = nl.ndarray((npg, _VH * _R), dtype=f32, buffer=nl.sbuf)
        _map_rows(pg, oht_sb, src, npg, _VH * _R)
        t_hbm = nl.ndarray((npg, _VH * _R), dtype=f32, buffer=nl.private_hbm, name=f"scr_{name}")
        nisa.dma_copy(dst=t_hbm, src=pg, **_X)
        scr[name] = t_hbm
    egp = nl.ndarray((npg, _VH), dtype=f32, buffer=nl.sbuf)
    _map_rows(egp, oht_sb, eg, npg, _VH)
    nisa.tensor_scalar(dst=egp, data=egp, op0=nl.add, operand0=keep_sb)
    eg_hbm = nl.ndarray((npg, _VH), dtype=f32, buffer=nl.private_hbm, name="scr_eg")
    nisa.dma_copy(dst=eg_hbm, src=egp, **_X)

    # ======================= recurrence (kernels/deltanet_decode.py) =======================
    S_sb = nl.ndarray((_R, nbh, _R), dtype=f32, buffer=nl.sbuf)
    runs = _head_runs(h0, h0 + _VH, crow, rows)
    for b in range(npg):
        for half, j0, j1, k0, k1, row0 in runs:
            src_t = state_a if half == 0 else state_b
            nisa.dma_copy(
                dst=S_sb[k0:k1, b * _VH + j0:b * _VH + j1, 0:_R],
                src=src_t.ap(pattern=[[_R, k1 - k0], [_R * _R, j1 - j0], [1, _R]],
                             offset=((b + 1) * rows + row0) * _R), **_X,
            )
    F = _VH * _R
    qn = nl.ndarray((nbh, _R), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=qn, src=scr["q"].ap(pattern=[[_R, nbh], [1, _R]], offset=0), **_X)
    kn = nl.ndarray((nbh, _R), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=kn, src=scr["k"].ap(pattern=[[_R, nbh], [1, _R]], offset=0), **_X)
    v_row = nl.ndarray((1, nbh * _R), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=v_row, src=scr["v"].ap(pattern=[[0, 1], [1, nbh * _R]], offset=0), **_X)
    b_row = nl.ndarray((1, nbh * _R), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_row, src=scr["b"].ap(pattern=[[0, 1], [1, nbh * _R]], offset=0), **_X)
    k_row = nl.ndarray((1, nbh * _R), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=k_row, src=scr["k"].ap(pattern=[[0, 1], [1, nbh * _R]], offset=0), **_X)
    eg_rep = nl.ndarray((_R, nbh), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=eg_rep, src=eg_hbm.ap(pattern=[[0, _R], [1, nbh]], offset=0), **_X)

    qT_ps = nl.ndarray((_R, nbh), dtype=f32, buffer=nl.psum)
    nisa.nc_transpose(dst=qT_ps, data=qn)
    qT = nl.ndarray((_R, nbh), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qT, src=qT_ps)
    kT_ps = nl.ndarray((_R, nbh), dtype=f32, buffer=nl.psum)
    nisa.nc_transpose(dst=kT_ps, data=kn)
    kT = nl.ndarray((_R, nbh), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kT, src=kT_ps)

    G = 4
    ngroups = (nbh + G - 1) // G
    for bh in range(nbh):
        nisa.tensor_scalar(dst=S_sb[0:_R, bh, 0:_R], data=S_sb[0:_R, bh, 0:_R], op0=nl.multiply,
                           operand0=eg_rep[0:_R, bh:bh + 1])
    ks_row = nl.ndarray((1, nbh * _R), dtype=f32, buffer=nl.sbuf)
    for gi in range(ngroups):
        g0, g1 = gi * G, min(nbh, gi * G + G)
        ks_ps = nl.ndarray((1, G * _R), dtype=f32, buffer=nl.psum)
        for bh in range(g0, g1):
            nisa.nc_matmul(dst=ks_ps[0:1, (bh - g0) * _R:(bh - g0 + 1) * _R], stationary=kT[0:_R, bh:bh + 1],
                           moving=S_sb[0:_R, bh, 0:_R])
        nisa.tensor_copy(dst=ks_row[0:1, g0 * _R:g1 * _R], src=ks_ps[0:1, 0:(g1 - g0) * _R])
    tmp_row = nl.ndarray((1, nbh * _R), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=tmp_row, data1=v_row, data2=ks_row, op=nl.subtract)
    d_row = nl.ndarray((1, nbh * _R), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=d_row, data1=tmp_row, data2=b_row, op=nl.multiply)
    if vec_outer:
        ones_row = nl.ndarray((1, _R), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=ones_row, value=1.0)
        for gi in range(ngroups):
            g0, g1 = gi * G, min(nbh, gi * G + G)
            db_ps = nl.ndarray((_R, G * _R), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=db_ps[0:_R, 0:(g1 - g0) * _R], stationary=ones_row[0:1, 0:_R],
                           moving=d_row[0:1, g0 * _R:g1 * _R])
            for bh in range(g0, g1):
                nisa.scalar_tensor_tensor(dst=S_sb[0:_R, bh, 0:_R],
                                          data=db_ps[0:_R, (bh - g0) * _R:(bh - g0 + 1) * _R],
                                          op0=nl.multiply, operand0=kT[0:_R, bh:bh + 1], op1=nl.add,
                                          operand1=S_sb[0:_R, bh, 0:_R])
    else:
        for gi in range(ngroups):
            g0, g1 = gi * G, min(nbh, gi * G + G)
            op_ps = nl.ndarray((_R, G * _R), dtype=f32, buffer=nl.psum)
            for bh in range(g0, g1):
                nisa.nc_matmul(dst=op_ps[0:_R, (bh - g0) * _R:(bh - g0 + 1) * _R],
                               stationary=k_row[0:1, bh * _R:(bh + 1) * _R], moving=d_row[0:1, bh * _R:(bh + 1) * _R])
            for bh in range(g0, g1):
                nisa.tensor_tensor(dst=S_sb[0:_R, bh, 0:_R], data1=S_sb[0:_R, bh, 0:_R],
                                   data2=op_ps[0:_R, (bh - g0) * _R:(bh - g0 + 1) * _R], op=nl.add)
    o_row = nl.ndarray((1, nbh * _R), dtype=f32, buffer=nl.sbuf)
    for gi in range(ngroups):
        g0, g1 = gi * G, min(nbh, gi * G + G)
        o_ps = nl.ndarray((1, G * _R), dtype=f32, buffer=nl.psum)
        for bh in range(g0, g1):
            nisa.nc_matmul(dst=o_ps[0:1, (bh - g0) * _R:(bh - g0 + 1) * _R], stationary=qT[0:_R, bh:bh + 1],
                           moving=S_sb[0:_R, bh, 0:_R])
        nisa.tensor_copy(dst=o_row[0:1, g0 * _R:g1 * _R], src=o_ps[0:1, 0:(g1 - g0) * _R])
    for b in range(npg):
        for half, j0, j1, k0, k1, row0 in runs:
            dst_t = state_a if half == 0 else state_b
            nisa.dma_copy(
                dst=dst_t.ap(pattern=[[_R, k1 - k0], [_R * _R, j1 - j0], [1, _R]],
                             offset=((b + 1) * rows + row0) * _R),
                src=S_sb[k0:k1, b * _VH + j0:b * _VH + j1, 0:_R], **_X,
            )

    # ======================= core output -> request order, gated RMSNorm =======================
    o_hbm = nl.ndarray((npg, F), dtype=f32, buffer=nl.private_hbm, name="scr_o")
    nisa.dma_copy(dst=o_hbm.ap(pattern=[[0, 1], [1, npg * F]], offset=0), src=o_row, **_X)
    o_pg = nl.ndarray((npg, F), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=o_pg, src=o_hbm, **_X)
    core = nl.ndarray((n, F), dtype=f32, buffer=nl.sbuf)
    _map_rows(core, oh_sb, o_pg, n, F)
    zf = nl.ndarray((n, F), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=zf, src=proj[0:n, _Z0:_Z0 + F])
    sz = nl.ndarray((n, F), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sz, op=nl.silu, data=zf)
    y_half = nl.ndarray((n, F), dtype=bf16, buffer=nl.sbuf)
    for vh in range(_VH):
        sl = slice(vh * _R, (vh + 1) * _R)
        sq = nl.ndarray((n, _R), dtype=f32, buffer=nl.sbuf)
        ss = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq, op=nl.square, data=core[0:n, sl], reduce_op=nl.add, reduce_res=ss)
        var = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=var, data=ss, op0=nl.multiply, operand0=1.0 / _R)
        rn = nl.ndarray((n, 1), dtype=f32, buffer=nl.sbuf)
        nisa.activation(dst=rn, op=nl.rsqrt, data=var, bias=eps)
        t_bf = nl.ndarray((n, _R), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t_bf, data=core[0:n, sl], op0=nl.multiply, operand0=rn)
        t2 = nl.ndarray((n, _R), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t2, data1=nw, data2=t_bf, op=nl.multiply)
        nisa.tensor_tensor(dst=y_half[0:n, sl], data1=t2, data2=sz[0:n, sl], op=nl.multiply)

    # ======================= out_proj + all-reduce + residual =======================
    y_full = _swap_halves(y_half, c, F, n, "y", bf16)
    yT = _transpose_rows(y_full, n, VD)
    o_part = nl.ndarray((n, Hc), dtype=bf16, buffer=nl.sbuf)
    ws.proj(o_part, yT, w_out, c * Hc, Hc, out_pool)
    mix = _all_reduce_cols(o_part, c, Hc, n, H, rg, "mix", bf16)
    h1 = nl.ndarray((n, H), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=h1, data1=h_sb, data2=mix, op=nl.add)

    if debug == 1:  # h1, the residual after the mixer
        nisa.dma_copy(dst=out[0:n, c * Hc:(c + 1) * Hc], src=h1[0:n, c * Hc:(c + 1) * Hc], **_X)
        return out, state_a, state_b
    if debug == 2:  # y, the gated-norm output (value_dim columns)
        nisa.dma_copy(dst=out[0:n, 0:VD], src=y_full, **_X)
        return out, state_a, state_b

    # ======================= MLP =======================
    x2 = nl.ndarray((n, H), dtype=bf16, buffer=nl.sbuf)
    _rmsnorm(x2, h1, ln2, n, H, eps)
    x2T = _transpose_rows(x2, n, H)
    gate = nl.ndarray((n, Ic), dtype=bf16, buffer=nl.sbuf)
    ws.proj(gate, x2T, w_gate, c * Ic, Ic, mlp_pool)
    up = nl.ndarray((n, Ic), dtype=bf16, buffer=nl.sbuf)
    ws.proj(up, x2T, w_up, c * Ic, Ic, mlp_pool)
    sg = nl.ndarray((n, Ic), dtype=bf16, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.silu, data=gate)
    m_half = nl.ndarray((n, Ic), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=m_half, data1=sg, data2=up, op=nl.multiply)
    m_full = _swap_halves(m_half, c, Ic, n, "m", bf16)
    mT = _transpose_rows(m_full, n, I)
    d_part = nl.ndarray((n, Hc), dtype=bf16, buffer=nl.sbuf)
    ws.proj(d_part, mT, w_down, c * Hc, Hc, mlp_pool)
    mlp = _all_reduce_cols(d_part, c, Hc, n, H, rg, "mlp", bf16)
    h2 = nl.ndarray((n, Hc), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=h2, data1=h1[0:n, c * Hc:(c + 1) * Hc], data2=mlp[0:n, c * Hc:(c + 1) * Hc], op=nl.add)
    nisa.dma_copy(dst=out[0:n, c * Hc:(c + 1) * Hc], src=h2, **_X)
    return out, state_a, state_b


_wrapped = wrap_nki(_dn_layer_kernel)


def dn_layer_step(h, ln1_w, ln2_w, w_in, conv_w, a_log, dt_bias, norm_w, w_out, w_gate, w_up, w_down,
                  state_a, state_b, oh, keep, ranks: tuple, eps: float, vec_outer: bool = False, debug: int = 0, nbuf_in: int = 12, nbuf_mlp: int = 20):
    """Run one DeltaNet decoder layer of a decode step (see the module docstring). Returns h2 [n, H]."""
    out, _, _ = _wrapped[2](
        h=h.contiguous(), ln1_w=ln1_w, ln2_w=ln2_w, w_in=w_in, conv_w=conv_w, a_log=a_log, dt_bias=dt_bias,
        norm_w=norm_w, w_out=w_out, w_gate=w_gate, w_up=w_up, w_down=w_down, state_a=state_a, state_b=state_b,
        oh=oh.contiguous(), oh_t=oh.t().contiguous(), keep=keep.contiguous(), replica_groups=ranks,
        eps=float(eps), vec_outer=int(vec_outer), debug=int(debug), nbuf_in=int(nbuf_in), nbuf_mlp=int(nbuf_mlp),
    )
    return out
