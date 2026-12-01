"""Chunked gated delta rule for prefill (single-shot, zero initial state), on NKI.

The same algorithm and the same order of operations as
``deltanet.chunk_gated_delta_rule`` with 128-token chunks, float32 throughout:

    per chunk (tokens on the partitions):
        gc      = cumsum(g)                              (a matmul with triangular ones)
        D       = exp((gc_i - gc_j) * lower) * lower
        A       = -((k*beta) k^T * D) * strictly_lower
        T       = (I - A)^-1                             (blocked doubling, 7 rounds)
        u       = T (v*beta);  w = T (k*beta*e^gc)
    sequentially over chunks, with the state S [dk, dv]:
        v_new   = u - w S
        o       = (q e^gc) S + (q k^T * D) v_new
        S       = e^gc_last S + (k e^(gc_last - gc))^T v_new

Heads are split over the two logical cores.
"""

import torch
from torch import Tensor

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

_C = 128


def _tp(dst_sb, src_sb):
    """dst_sb[128, 128] = src_sb^T (float32, through PSUM)."""
    ps = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=ps, data=src_sb)
    nisa.tensor_copy(dst=dst_sb, src=ps)


@nki.jit
def _dn_prefill_kernel(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    consts: Tensor,
    masks: Tensor,
    masks_t: Tensor,
    z: Tensor,
    norm_w: Tensor,
    eps: float,
):
    """
    Args:
        q, k, v: ``[H, T, 128]`` float32 (q already scaled by dk^-0.5; q, k l2-normalised).
        g, beta: ``[H, T]`` float32.
        consts: ``[4, 128, 128]`` float32: U (cumsum, U[j, i] = i >= j), lower (i >= j),
            strictly lower (i > j), identity.
        masks, masks_t: ``[7, 128, 128]`` float32, the doubling quadrant masks and their transposes.

        z: ``[H, T, 128]`` bf16, the output gate (head-major).
        norm_w: ``[1, 128]`` bf16, the gated RMSNorm weight.
        eps: the norm's epsilon.

    Returns:
        ``(y [H, T, 128] bf16, S [H, 128, 128] float32)``: y is the delta rule's
        output after the gated RMSNorm of ``Qwen3_5GatedDeltaNet._output``
        (normalise in float32, scale by the weight in bf16, gate by silu(z) in float32).
    """
    _, n_prgs, prg_id = get_verified_program_sharding_info("dn_prefill", (0, 1), 2)
    H, T, D = q.shape
    NC = T // _C
    # value heads of this core: an uneven split when H is odd (TP16 of 27B: 3 heads, 2 + 1)
    Hc = H // n_prgs + (1 if prg_id < H % n_prgs else 0)
    h0 = prg_id * (H // n_prgs) + min(prg_id, H % n_prgs)
    nrounds = masks.shape[0]

    # bf16 output: the reference's _output casts the gated result to the model dtype
    # (``core.to(self.dtype)``) before out_proj; this is that same tensor.
    o = nl.ndarray((H, T, D), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    s_out = nl.ndarray((H, D, D), dtype=nl.float32, buffer=nl.shared_hbm)

    U = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.sbuf)
    LOW = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.sbuf)
    SLOW = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.sbuf)
    EYE = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=U, src=consts[0])
    nisa.dma_copy(dst=LOW, src=consts[1])
    nisa.dma_copy(dst=SLOW, src=consts[2])
    nisa.dma_copy(dst=EYE, src=consts[3])
    MK = nl.ndarray((_C, nrounds, _C), dtype=nl.float32, buffer=nl.sbuf)
    MKT = nl.ndarray((_C, nrounds, _C), dtype=nl.float32, buffer=nl.sbuf)
    for r_ in range(nrounds):
        nisa.dma_copy(dst=MK[0:_C, r_, 0:_C], src=masks[r_])
        nisa.dma_copy(dst=MKT[0:_C, r_, 0:_C], src=masks_t[r_])
    ones_row = nl.ndarray((1, _C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_row, value=1.0)
    # the norm weight on every partition
    NW = nl.ndarray((_C, D), dtype=norm_w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=NW, src=norm_w.ap(pattern=[[0, _C], [1, D]], offset=0))

    HG = 2  # heads per group: units of a group interleave, phase by phase
    for g0 in range(0, Hc, HG):
        heads = list(range(h0 + g0, h0 + min(Hc, g0 + HG)))
        units = [(h, c) for h in heads for c in range(NC)]
        NU = len(units)
        T_ = lambda: nl.ndarray((_C, NU, _C), dtype=nl.float32, buffer=nl.sbuf)
        QC, KC, VB, KB, DM, KT, QT, AA, INV, INVT, UU, WT, ATT, QET, KD = (T_() for _ in range(15))
        GC = nl.ndarray((_C, NU), dtype=nl.float32, buffer=nl.sbuf)
        EGC = nl.ndarray((_C, NU), dtype=nl.float32, buffer=nl.sbuf)
        EL = nl.ndarray((_C, NU), dtype=nl.float32, buffer=nl.sbuf)

        # ---- phase A: per-unit preparation
        for ui, (h, c) in enumerate(units):
            t0 = c * _C
            kc = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.sbuf)
            vc = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=QC[0:_C, ui, 0:D], src=q[h, t0 : t0 + _C, 0:D])
            nisa.dma_copy(dst=kc, src=k[h, t0 : t0 + _C, 0:D])
            nisa.dma_copy(dst=vc, src=v[h, t0 : t0 + _C, 0:D])
            nisa.dma_copy(dst=KC[0:_C, ui, 0:D], src=k[h, t0 : t0 + _C, 0:D])
            gcl = nl.ndarray((_C, 1), dtype=nl.float32, buffer=nl.sbuf)
            bcl = nl.ndarray((_C, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=gcl, src=g.ap(pattern=[[1, _C], [1, 1]], offset=h * T + t0))
            nisa.dma_copy(dst=bcl, src=beta.ap(pattern=[[1, _C], [1, 1]], offset=h * T + t0))
            nisa.tensor_scalar(dst=KB[0:_C, ui, 0:D], data=kc, op0=nl.multiply, operand0=bcl[0:_C, 0:1])
            nisa.tensor_scalar(dst=VB[0:_C, ui, 0:D], data=vc, op0=nl.multiply, operand0=bcl[0:_C, 0:1])
            gc_ps = nl.ndarray((_C, 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=gc_ps, stationary=U, moving=gcl)
            nisa.tensor_copy(dst=GC[0:_C, ui : ui + 1], src=gc_ps)
            gr_ps = nl.ndarray((1, _C), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=gr_ps, stationary=gcl, moving=U)
            gr = nl.ndarray((1, _C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=gr, src=gr_ps)
            GB_ps = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=GB_ps, stationary=ones_row, moving=gr)
            # D = exp((gc_i - gc_j) * lower) * lower
            dm = DM[0:_C, ui, 0:_C]
            nisa.tensor_scalar(dst=dm, data=GB_ps, op0=nl.subtract, operand0=GC[0:_C, ui : ui + 1], reverse0=True)
            nisa.tensor_tensor(dst=dm, data1=dm, data2=LOW, op=nl.multiply)
            nisa.activation(dst=dm, op=nl.exp, data=dm)
            nisa.tensor_tensor(dst=dm, data1=dm, data2=LOW, op=nl.multiply)
            # e^gc, e^gc_last, e^(gc_last - gc)
            nisa.activation(dst=EGC[0:_C, ui : ui + 1], op=nl.exp, data=GC[0:_C, ui : ui + 1])
            glast = nl.ndarray((_C, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=glast, src=GB_ps[0:_C, _C - 1 : _C])
            nisa.activation(dst=EL[0:_C, ui : ui + 1], op=nl.exp, data=glast)
            dl = nl.ndarray((_C, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dl, data1=glast, data2=GC[0:_C, ui : ui + 1], op=nl.subtract)
            nisa.activation(dst=dl, op=nl.exp, data=dl)
            nisa.tensor_scalar(dst=KD[0:_C, ui, 0:D], data=kc, op0=nl.multiply, operand0=dl[0:_C, 0:1])
            # transposes
            for dst_t, src_t in ((KT, kc), (QT, QC[0:_C, ui, 0:D])):
                ps = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=ps, data=src_t)
                nisa.tensor_copy(dst=dst_t[0:_C, ui, 0:_C], src=ps)
            kbT = nl.ndarray((D, _C), dtype=nl.float32, buffer=nl.sbuf)
            _tp(kbT, KB[0:_C, ui, 0:D])
            # A = -((kb k^T) * D) * strictly_lower
            kk_ps = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=kk_ps, stationary=kbT, moving=KT[0:_C, ui, 0:_C])
            a_ = AA[0:_C, ui, 0:_C]
            nisa.tensor_tensor(dst=a_, data1=kk_ps, data2=dm, op=nl.multiply)
            nisa.tensor_scalar(dst=a_, data=a_, op0=nl.multiply, operand0=-1.0)
            nisa.tensor_tensor(dst=a_, data1=a_, data2=SLOW, op=nl.multiply)
            nisa.tensor_copy(dst=INV[0:_C, ui, 0:_C], src=EYE)
            nisa.tensor_copy(dst=INVT[0:_C, ui, 0:_C], src=EYE)
            # attn_i = (q k^T) * D, and its transpose
            qk_ps = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=qk_ps, stationary=QT[0:_C, ui, 0:_C], moving=KT[0:_C, ui, 0:_C])
            att = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=att, data1=qk_ps, data2=dm, op=nl.multiply)
            _tp(ATT[0:_C, ui, 0:_C], att)
            qe = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=qe, data=QC[0:_C, ui, 0:D], op0=nl.multiply, operand0=EGC[0:_C, ui : ui + 1])
            _tp(QET[0:_C, ui, 0:_C], qe)

        # ---- phase B: T = (I - A)^-1 by doubling, round-major over the units
        for r_ in range(nrounds):
            for ui in range(NU):
                a_ = AA[0:_C, ui, 0:_C]
                inv = INV[0:_C, ui, 0:_C]
                invT = INVT[0:_C, ui, 0:_C]
                pt_ps = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pt_ps, stationary=a_, moving=invT)  # (inv A)^T
                PT = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=PT, src=pt_ps)
                q_ps = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=q_ps, stationary=PT, moving=inv)  # inv A inv
                qt_ps = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=qt_ps, stationary=inv, moving=PT)  # its transpose
                tmp = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=tmp, data1=q_ps, data2=MK[0:_C, r_, 0:_C], op=nl.multiply)
                tmpT = nl.ndarray((_C, _C), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=tmpT, data1=qt_ps, data2=MKT[0:_C, r_, 0:_C], op=nl.multiply)
                nisa.tensor_tensor(dst=inv, data1=inv, data2=tmp, op=nl.add)
                nisa.tensor_tensor(dst=invT, data1=invT, data2=tmpT, op=nl.add)

        # ---- phase C: u = T vb, w = T (kb e^gc) (w transposed for the state matmul)
        for ui in range(NU):
            invT = INVT[0:_C, ui, 0:_C]
            u_ps = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=u_ps, stationary=invT, moving=VB[0:_C, ui, 0:D])
            nisa.tensor_copy(dst=UU[0:_C, ui, 0:D], src=u_ps)
            kbe = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=kbe, data=KB[0:_C, ui, 0:D], op0=nl.multiply, operand0=EGC[0:_C, ui : ui + 1])
            w_ps = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=w_ps, stationary=invT, moving=kbe)
            w = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=w, src=w_ps)
            _tp(WT[0:_C, ui, 0:_C], w)

        # ---- phase D: the recurrence, heads of the group interleaved
        SS = nl.ndarray((D, len(heads), D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=SS, value=0.0)
        for c in range(NC):
            for hi, h in enumerate(heads):
                ui = hi * NC + c
                S = SS[0:D, hi, 0:D]
                ws_ps = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=ws_ps, stationary=WT[0:_C, ui, 0:_C], moving=S)
                vn = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=vn, data1=UU[0:_C, ui, 0:D], data2=ws_ps, op=nl.subtract)
                in_ps = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=in_ps, stationary=QET[0:_C, ui, 0:_C], moving=S)
                inter = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=inter, src=in_ps)
                pv_ps = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=pv_ps, stationary=ATT[0:_C, ui, 0:_C], moving=vn)
                oc = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=oc, data1=inter, data2=pv_ps, op=nl.add)
                # gated RMSNorm over dv (the free axis), with the reference's own dtypes
                # (Qwen3_5GatedDeltaNet._output): normalise in float32, cast to the model
                # dtype (bf16) and scale by the bf16 weight, gate by silu(z) in float32,
                # cast the result to bf16. No step is in a lower precision than there.
                sq = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.sbuf)
                ssq = nl.ndarray((_C, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=sq, data1=oc, data2=oc, op=nl.multiply)
                nisa.tensor_reduce(dst=ssq, op=nl.add, data=sq, axis=(1,))
                rs = nl.ndarray((_C, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=rs, data=ssq, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=eps)
                nisa.activation(dst=rs, op=nl.rsqrt, data=rs)
                nb = nl.ndarray((_C, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=nb, data=oc, op0=nl.multiply, operand0=rs[0:_C, 0:1])
                nw_ = nl.ndarray((_C, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=nw_, data1=NW, data2=nb, op=nl.multiply)
                zc = nl.ndarray((_C, D), dtype=z.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=zc, src=z[h, c * _C : (c + 1) * _C, 0:D])
                sz = nl.ndarray((_C, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=sz, op=nl.silu, data=zc)
                yb = nl.ndarray((_C, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=yb, data1=nw_, data2=sz, op=nl.multiply)
                nisa.dma_copy(dst=o[h, c * _C : (c + 1) * _C, 0:D], src=yb)
                up_ps = nl.ndarray((D, D), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=up_ps, stationary=KD[0:_C, ui, 0:D], moving=vn)
                nisa.scalar_tensor_tensor(
                    dst=S, data=S, op0=nl.multiply, operand0=EL[0:_C, ui : ui + 1], op1=nl.add, operand1=up_ps
                )
        for hi, h in enumerate(heads):
            nisa.dma_copy(dst=s_out[h], src=SS[0:D, hi, 0:D])
    return o, s_out


def _constants(device):
    c = _C
    rows = torch.arange(c, device=device).reshape(c, 1)
    cols = torch.arange(c, device=device).reshape(1, c)
    consts = torch.stack(
        [
            (cols >= rows).to(torch.float32),  # U[j, i] = i >= j (rows=j, cols=i)
            (rows >= cols).to(torch.float32),  # lower
            (rows > cols).to(torch.float32),  # strictly lower
            torch.eye(c, dtype=torch.float32, device=device),
        ]
    )
    masks = []
    width = 1
    while width < c:
        quadrant = (
            (rows // (2 * width) == cols // (2 * width))
            & (rows // width % 2 == 1)
            & (cols // width % 2 == 0)
        )
        masks.append(quadrant.to(torch.float32))
        width *= 2
    masks = torch.stack(masks)
    return consts, masks, masks.transpose(-1, -2).contiguous()


def chunk_gated_delta_rule_nki(query, key, value, g, beta, z, norm_w, eps):
    """``chunk_gated_delta_rule`` (chunk 128, zero initial state) on the kernel.

    Args as ``deltanet.chunk_gated_delta_rule`` with batch 1: ``[1, H, T, d]`` /
    ``[1, H, T]``. Returns ``(output [1, H, T, dv], final_state [1, H, dk, dv])``.
    """
    _, H, T, dk = query.shape
    consts, masks, masks_t = _constants(query.device)
    o, s = wrap_nki(_dn_prefill_kernel)[2](
        q=(query * (dk**-0.5)).reshape(H, T, dk).contiguous(),
        k=key.reshape(H, T, dk).contiguous(),
        v=value.reshape(H, T, -1).contiguous(),
        g=g.reshape(H, T).contiguous(),
        beta=beta.reshape(H, T).contiguous(),
        consts=consts,
        masks=masks,
        masks_t=masks_t,
        z=z.contiguous(),
        norm_w=norm_w.reshape(1, -1).contiguous(),
        eps=float(eps),
    )
    return o, s.unsqueeze(0)
