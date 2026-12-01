"""DeltaNet decode front end in one NKI kernel (fused-kernel step 3a).

From the normalized hidden states to the page-ordered inputs of ``deltanet_decode_step``:

    [qkv | z | b | a] = x @ W_in                     (bf16, streamed weight)
    mixed = silu(conv taps over [conv window, qkv])  (bf16, the torch op order)
    q = l2norm(q) * dk^-0.5,  k = l2norm(k),  v       (float32)
    beta = sigmoid(b),  e^g = exp(-exp(A_log) * softplus(a + dt_bias))
    to pages (one-hot): q, k, v, beta (over dv), e^g (+ keep), new conv window (+ keep * old)

It replaces ``_project`` and the torch part of ``_forward_decode_kernel`` before the
recurrence, with the same arithmetic.

Work split at LNC=2: core c owns value heads 6c..6c+5, which read key heads 2c and 2c+1
only (value head h * 3 + j reads key head h), so the two cores need no data from each other.
``W_in`` is a per-core head-aligned copy built after loading (``build_front_weights``):

    core c block (2304 columns): [q (256) | k (256) | v (768) | z (768) | b (6) | a (6) | 0 (244)]

The requests-to-pages maps are exact: one-hot float32 matmuls, one non-zero term per sum.

Shapes at TP=4: H = 5120, 4 key heads and 12 value heads of 128, conv_dim 2560, value_dim 1536.
"""

import torch

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

_R = 128
_BANK = 512  # float32 columns of one PSUM bank
_GROUP = 4  # at most this many PSUM banks per projection column group
_KH = 2  # key heads per core
_VH = 6  # value heads per core
_CH = (2 * _KH + _VH) * _R  # conv channels per core: 1280
_BLOCK = 2304  # W_in columns per core
_Z0 = _CH  # z columns in a core block
_B0 = _CH + _VH * _R  # b columns
_A0 = _B0 + _VH  # a columns
_TAPS = 3  # cached conv taps (kernel size 4)


def _queue(i):
    m = i % 3
    if m == 0:
        return dict(dge_mode=nisa.dge_mode.swdge)
    return dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync if m == 1 else nisa.engine.scalar)


def _transpose_rows(x_sb, n, K):
    """x [n, K] @ SBUF -> xT [128, K / 128, n] @ SBUF (the stationary operand of a projection)."""
    KT = (K + _R - 1) // _R  # a last partial tile (K % 128 rows) when K is not a multiple of 128
    xT = nl.ndarray((_R, KT, n), dtype=x_sb.dtype, buffer=nl.sbuf)
    for kt in range(KT):
        kp = min(_R, K - kt * _R)
        tp = nl.ndarray((_R, n), dtype=x_sb.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[0:kp, 0:n], data=x_sb[0:n, kt * _R:kt * _R + kp])
        nisa.tensor_copy(dst=xT[0:kp, kt, 0:n], src=tp[0:kp, 0:n])
    return xT


def proj_stream(out_sb, xT, w, c0, Nc, q0=0):
    """out_sb[n, Nc] (bf16) = x @ w[:, c0:c0 + Nc]; w [K, N] bf16 @ HBM.

    Columns in even groups of at most _GROUP PSUM banks (outer loop), K tiles inner, ascending
    K accumulation (the compiler's order). One [128, group] weight tile per DMA.
    """
    _, KT, n = xT.shape
    ng = (Nc + _GROUP * _BANK - 1) // (_GROUP * _BANK)
    gw = ((Nc + ng - 1) // ng + _R - 1) // _R * _R
    q = q0
    for g0 in range(0, Nc, gw):
        g1 = min(Nc, g0 + gw)
        width = g1 - g0
        nb = (width + _BANK - 1) // _BANK
        ps = [nl.ndarray((n, _BANK), dtype=nl.float32, buffer=nl.psum) for _ in range(nb)]
        for kt in range(KT):
            wt = nl.ndarray((_R, width), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=wt, src=w[kt * _R:(kt + 1) * _R, c0 + g0:c0 + g1], **_queue(q))
            q += 1
            for b in range(nb):
                a, e = b * _BANK, min(width, (b + 1) * _BANK)
                nisa.nc_matmul(dst=ps[b][0:n, 0:e - a], stationary=xT[0:_R, kt, 0:n],
                               moving=wt[0:_R, a:e], accumulate=(kt > 0))
        for b in range(nb):
            a, e = b * _BANK, min(width, (b + 1) * _BANK)
            nisa.tensor_copy(dst=out_sb[0:n, g0 + a:g0 + e], src=ps[b][0:n, 0:e - a])
    return q


def _map_rows(dst_sb, sel, src_sb, rows_out, F):
    """dst_sb[rows_out, F] = sel^T @ src_sb, float32 (sel one-hot: an exact row selection/scatter)."""
    for c0 in range(0, F, _BANK):
        c1 = min(F, c0 + _BANK)
        ps = nl.ndarray((rows_out, _BANK), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps[0:rows_out, 0:c1 - c0], stationary=sel, moving=src_sb[:, c0:c1])
        nisa.tensor_copy(dst=dst_sb[0:rows_out, c0:c1], src=ps[0:rows_out, 0:c1 - c0])


def _conv_segments(c, KH: int = _KH, VH: int = _VH, n_cores: int = 2):
    """(column in the core's channel block, page row of tap 0, rows) for q, k, v of core c.

    A rank's conv channels are [q (KHr heads) | k (KHr) | v (VHr)] of 128, KHr = n_cores * KH;
    core c owns key heads KH c.. and value heads VH c... (TP=4: KH = 2, VH = 6.)
    """
    KHr = n_cores * KH
    return ((0, KH * c, KH), (KH * _R, KHr + KH * c, KH), (2 * KH * _R, 2 * KHr + VH * c, VH))


def core_heads(KHr: int, VHr: int, c: int, n_cores: int = 2):
    """(KH, k0, VH, h0) of core c: its key heads k0.. (KH of them) and value heads h0.. (VH).

    Key heads split evenly over the cores, or, with fewer key heads than cores (27B at TP16:
    one key head), every core uses all of them (shared). Value heads split as evenly as they
    can: 3 heads over two cores are 2 + 1.
    """
    if KHr >= n_cores:
        KH, k0 = KHr // n_cores, c * (KHr // n_cores)
    else:
        KH, k0 = KHr, 0
    VH = VHr // n_cores + (1 if c < VHr % n_cores else 0)
    h0 = c * (VHr // n_cores) + min(c, VHr % n_cores)
    return KH, k0, VH, h0


def conv_segments(KHr: int, KH: int, k0: int, VH: int, h0: int):
    """(column in the core's channel block, page row of tap 0, rows) for the q, k, v channels of a
    core with key heads k0.. (KH) and value heads h0.. (VH), in a rank of KHr key heads."""
    return ((0, k0, KH), (KH * _R, KHr + k0, KH), (2 * KH * _R, 2 * KHr + h0, VH))


def geometry(KH: int, VH: int) -> dict:
    """Per-core column layout of the front-end weight block for KH key and VH value heads per core."""
    CH = (2 * KH + VH) * _R
    B0 = CH + VH * _R
    A0 = B0 + VH
    return dict(KH=KH, VH=VH, CH=CH, Z0=CH, B0=B0, A0=A0, BLOCK=(A0 + VH + 255) // 256 * 256)


@nki.jit
def _dn_front_kernel(x, w_in, conv_w, a_log, dt_bias, state_a, oh, oh_t, keep):
    """See the module docstring.

    Args:
        x: [n, H] bf16, the normalized hidden states.
        w_in: [H, 2 * 2304] bf16, the per-core head-aligned input projection.
        conv_w: [4, 2 * 1280] bf16, conv taps of each core's channels ([q | k | v]).
        a_log, dt_bias: [1, 12] float32.
        state_a: [P, rows, 128] float32, the state pages' first half (conv window rows 0..59).
        oh: [Np, n] float32, oh[p, r] = 1 when request r uses page p + 1 this step.
        oh_t: [n, Np] float32, its transpose.
        keep: [Np, 1] float32, 1 for a page no live request uses.

    Returns:
        q, k, v, beta [Np, 12 * 128] f32; eg [Np, 12] f32; conv_new [Np, 60 * 128] f32;
        z [n, 1536] bf16.
    """
    _, n_prgs, c = get_verified_program_sharding_info("dn_front", (0, 1), 2)
    n, H = x.shape
    npg = oh.shape[0]
    P, rows, _ = state_a.shape
    HV = n_prgs * _VH
    conv_dim = n_prgs * _CH
    crow = _TAPS * conv_dim // _R
    f32, bf16 = nl.float32, nl.bfloat16

    q_out = nl.ndarray((npg, HV * _R), dtype=f32, buffer=nl.shared_hbm)
    k_out = nl.ndarray((npg, HV * _R), dtype=f32, buffer=nl.shared_hbm)
    v_out = nl.ndarray((npg, HV * _R), dtype=f32, buffer=nl.shared_hbm)
    b_out = nl.ndarray((npg, HV * _R), dtype=f32, buffer=nl.shared_hbm)
    eg_out = nl.ndarray((npg, HV), dtype=f32, buffer=nl.shared_hbm)
    conv_out = nl.ndarray((npg, crow * _R), dtype=f32, buffer=nl.shared_hbm)
    z_out = nl.ndarray((n, HV * _R), dtype=x.dtype, buffer=nl.shared_hbm)

    # ---- small operands
    oh_sb = nl.ndarray((npg, n), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=oh_sb, src=oh)
    oht_sb = nl.ndarray((n, npg), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=oht_sb, src=oh_t)
    keep_sb = nl.ndarray((npg, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=keep_sb, src=keep)
    # conv taps of this core's channels, on every request row: [n, 4, 1280]
    cw_bf = nl.ndarray((n, 4, _CH), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=cw_bf, src=conv_w.ap(pattern=[[0, n], [conv_dim, 4], [1, _CH]], offset=c * _CH))
    alog_sb = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=alog_sb, src=a_log.ap(pattern=[[0, n], [1, _VH]], offset=c * _VH))
    dtb_sb = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=dtb_sb, src=dt_bias.ap(pattern=[[0, n], [1, _VH]], offset=c * _VH))

    # ---- the cached conv window of every page, this core's channels: [Np, 3 * 1280]
    win = nl.ndarray((npg, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    for t in range(_TAPS):
        for col, row0, nr in _conv_segments(c):
            nisa.dma_copy(
                dst=win[0:npg, t * _CH + col:t * _CH + col + nr * _R],
                src=state_a.ap(pattern=[[rows * _R, npg], [1, nr * _R]],
                               offset=(rows + t * conv_dim // _R + row0) * _R),
            )

    # ---- projection (the weight stream)
    x_sb = nl.ndarray((n, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    xT = _transpose_rows(x_sb, n, H)
    proj = nl.ndarray((n, _BLOCK), dtype=x.dtype, buffer=nl.sbuf)
    proj_stream(proj, xT, w_in, c * _BLOCK, _BLOCK)
    nisa.dma_copy(dst=z_out[0:n, c * _VH * _R:(c + 1) * _VH * _R], src=proj[0:n, _Z0:_Z0 + _VH * _R])

    # ---- the window of each request (request order): [n, 3 * 1280] float32
    prev = nl.ndarray((n, _TAPS * _CH), dtype=f32, buffer=nl.sbuf)
    _map_rows(prev, oh_sb, win, n, _TAPS * _CH)

    # ---- depthwise conv + silu, each op rounded to bf16 as in torch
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

    # ---- q, k: L2 norm per key head (q also * dk^-0.5), expanded to the core's 6 value heads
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

    # ---- beta = sigmoid(b), e^g = exp(-exp(A_log) * softplus(a + dt_bias)), beta over dv
    bf = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=bf, src=proj[0:n, _B0:_B0 + _VH])
    beta = nl.ndarray((n, _VH), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=beta, op=nl.sigmoid, data=bf)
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

    # ---- to page order and out (this core's heads / channels)
    hc = slice(c * _VH * _R, (c + 1) * _VH * _R)
    for src, dst in ((qx, q_out), (kx, k_out), (actf, v_out), (bx, b_out)):
        pg = nl.ndarray((npg, _VH * _R), dtype=f32, buffer=nl.sbuf)
        if src is actf:
            vsl = nl.ndarray((n, _VH * _R), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vsl, src=actf[0:n, 2 * _KH * _R:_CH])
            _map_rows(pg, oht_sb, vsl, npg, _VH * _R)
        else:
            _map_rows(pg, oht_sb, src, npg, _VH * _R)
        nisa.dma_copy(dst=dst[0:npg, hc], src=pg)
    egp = nl.ndarray((npg, _VH), dtype=f32, buffer=nl.sbuf)
    _map_rows(egp, oht_sb, eg, npg, _VH)
    nisa.tensor_scalar(dst=egp, data=egp, op0=nl.add, operand0=keep_sb)
    nisa.dma_copy(dst=eg_out[0:npg, c * _VH:(c + 1) * _VH], src=egp)

    # new window [prev taps 1, 2 | qkv] in request order, to pages, plus keep * old window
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
            nisa.dma_copy(dst=conv_out[0:npg, r0 * _R:(r0 + nr) * _R],
                          src=newp[0:npg, t * _CH + col:t * _CH + col + nr * _R])
    return q_out, k_out, v_out, b_out, eg_out, conv_out, z_out


_wrapped = wrap_nki(_dn_front_kernel)


def dn_front_step(x, w_in, conv_w, a_log, dt_bias, state_a, oh, keep):
    """Run the front kernel. Returns page-ordered q, k, v, beta [Np, 12, 128], eg [Np, 12],
    conv_new [Np, 60, 128] (float32) and z [n, 1536] (bf16)."""
    npg = oh.shape[0]
    q, k, v, b, eg, conv, z = _wrapped[2](
        x=x.contiguous(), w_in=w_in, conv_w=conv_w, a_log=a_log, dt_bias=dt_bias, state_a=state_a,
        oh=oh.contiguous(), oh_t=oh.t().contiguous(), keep=keep.contiguous(),
    )
    H = eg.shape[1]
    return (q.view(npg, H, _R), k.view(npg, H, _R), v.view(npg, H, _R), b.view(npg, H, _R), eg,
            conv.view(npg, -1, _R), z)


def build_front_weights(qkv_w, z_w, ba_w, conv1d_w, num_cores: int = 2):
    """The per-core head-aligned copies: W_in [H, cores * BLOCK] and conv_w [4, cores * CH] (bf16).

    qkv_w [H, conv_dim] = [q | k | v]; z_w [H, value_dim]; ba_w [H, 2 VHr] = [b | a];
    conv1d_w [conv_dim, 4]. The head counts of the rank follow from the shapes. Each core's
    block has the layout of geometry(KH, VH) for its own heads (core_heads); BLOCK and CH are
    the widest core's, the others are zero-padded (TP=4: BLOCK 2304, CH 1280; TP=8: 1280, 640;
    TP=16 with a shared key head: 1024, 512).
    """
    Hd = qkv_w.shape[0]
    VHr = ba_w.shape[1] // 2
    KHr = (qkv_w.shape[1] - VHr * _R) // (2 * _R)
    cores = [core_heads(KHr, VHr, c, num_cores) for c in range(num_cores)]
    BLOCK = max(geometry(KH, VH)["BLOCK"] for KH, _, VH, _ in cores)
    CH = max(geometry(KH, VH)["CH"] for KH, _, VH, _ in cores)
    blocks, convs = [], []
    for KH, k0, VH, h0 in cores:
        kq, kv = KH * _R, VH * _R
        q0, kk0, v0 = k0 * _R, (KHr + k0) * _R, (2 * KHr + h0) * _R
        cols = [qkv_w[:, q0:q0 + kq], qkv_w[:, kk0:kk0 + kq], qkv_w[:, v0:v0 + kv], z_w[:, h0 * _R:h0 * _R + kv],
                ba_w[:, h0:h0 + VH], ba_w[:, VHr + h0:VHr + h0 + VH]]
        width = sum(t.shape[1] for t in cols)
        cols.append(torch.zeros(Hd, BLOCK - width, dtype=qkv_w.dtype))
        blocks.append(torch.cat(cols, dim=1))
        ch = torch.cat([conv1d_w[q0:q0 + kq], conv1d_w[kk0:kk0 + kq], conv1d_w[v0:v0 + kv]], dim=0)  # [CH_c, 4]
        ch = torch.cat([ch, torch.zeros(CH - ch.shape[0], 4, dtype=ch.dtype)], dim=0)
        convs.append(ch.t())
    return torch.cat(blocks, dim=1).contiguous(), torch.cat(convs, dim=1).contiguous()
