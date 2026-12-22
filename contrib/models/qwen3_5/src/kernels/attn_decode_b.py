"""Decode attention over the paged KV cache (one KV head per rank), batched tail.

Same arithmetic as attn_decode.py, but
  * this step's key / value are read from the cache (the model writes them
    before the kernel runs), so the context is positions ``<= pos``;
  * the scores of all requests of a core land in ONE [R*G, ctx] tile
    (block-diagonal stationary: request r's q^T sits in columns r*G..r*G+G,
    zeros elsewhere, accumulated over r), so mask + softmax run once per core;
  * all DMAs on the hardware queues (no GpSimd / software DGE work).
"""

import os

import torch
from torch import Tensor

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

_P = 128
_NEG = -3.0e38
# v2 loads: each partition gets BS/128 consecutive tokens of a page (1 KB descriptors instead of
# 512 B; the score columns / tok_idx follow that token order), a third DMA queue (GpSimd
# software DGE), and all K pages before the V pages
_V2 = os.environ.get("QWEN3_5_ATTN_B_V2", "0") == "1"


@nki.jit
def _attn_decode_b_kernel(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    blocks: Tensor,
    pos: Tensor,
    tok_idx: Tensor,
    scale: float,
    G: int,
):
    """
    q: [n * G, d] bf16; k_cache / v_cache: [num_blocks, BS, d] bf16 (this step's
    token already written at position pos); blocks: [n, nblk] int32;
    pos: [n * G, 1] float32 (per query-head row); tok_idx: [1, ctx] float32.
    Returns [n * G, d] bf16.
    """
    _, n_prgs, prg_id = get_verified_program_sharding_info("attn_decode_b", (0, 1), 2)
    n, nblk = blocks.shape
    _, BS, d = k_cache.shape
    ND = d // _P
    ctx = nblk * BS
    NT = ctx // _P
    TPB_ = BS // _P

    out = nl.ndarray((n * G, d), dtype=q.dtype, buffer=nl.shared_hbm)

    if n_prgs == 1:
        r0, R = 0, n
    elif n == 1:
        r0, R = 0, (1 if prg_id == 0 else 0)
    else:
        half = (n + 1) // 2
        r0, R = (0, half) if prg_id == 0 else (half, n - half)
    if R == 0:
        return out
    RG = R * G

    qi = [0]

    def nxt():
        qi[0] += 1
        if _V2:
            e = qi[0] % 3
            if e == 2:
                return dict(dge_mode=nisa.dge_mode.swdge)
            return dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync if e else nisa.engine.scalar)
        return dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync if qi[0] % 2 else nisa.engine.scalar)

    blk_sb = nl.ndarray((n, nblk), dtype=blocks.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=blk_sb, src=blocks)

    # ---- pages of all R requests: K_all[p, r, t, :] = token t*128+p of request r
    K_all = nl.ndarray((_P, R, NT, d), dtype=k_cache.dtype, buffer=nl.sbuf)
    V_all = nl.ndarray((_P, R, NT, d), dtype=v_cache.dtype, buffer=nl.sbuf)
    if _V2:
        # K_all[p, r, j*TPB_ + u, :] = token j*BS + p*TPB_ + u (see _tok_order)
        order = [(K_all, k_cache, ri, j) for j in range(nblk) for ri in range(R)]
        order += [(V_all, v_cache, ri, j) for ri in range(R) for j in range(nblk)]
        for dst_t, src_t, ri, j in order:
            sel = blk_sb[r0 + ri : r0 + ri + 1, j : j + 1]
            nisa.dma_copy(
                dst=dst_t[0:_P, ri, j * TPB_ : (j + 1) * TPB_, 0:d],
                src=src_t.ap(pattern=[[TPB_ * d, _P], [1, TPB_ * d]], offset=0, scalar_offset=sel, indirect_dim=0),
                **nxt(),
            )
    for j in range(nblk if not _V2 else 0):
        for ri in range(R):
            sel = blk_sb[r0 + ri : r0 + ri + 1, j : j + 1]
            for dst_t, src_t in ((K_all, k_cache), (V_all, v_cache)):
                nisa.dma_copy(
                    dst=dst_t[0:_P, ri, j * TPB_ : (j + 1) * TPB_, 0:d],
                    src=src_t.ap(pattern=[[d, _P], [_P * d, TPB_], [1, d]], offset=0, scalar_offset=sel, indirect_dim=0),
                    **nxt(),
                )

    q_sb = nl.ndarray((RG, d), dtype=q.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_sb, src=q[r0 * G : r0 * G + RG, 0:d], **nxt())
    pos_sb = nl.ndarray((RG, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pos_sb, src=pos[r0 * G : r0 * G + RG, 0:1], **nxt())
    idx_f = nl.ndarray((RG, ctx), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx_f, src=tok_idx.ap(pattern=[[0, RG], [1, ctx]], offset=0), **nxt())

    # mask add: (idx > pos) * NEG   (computed early, off the critical path)
    madd = nl.ndarray((RG, ctx), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=madd, data=idx_f, op0=nl.greater, operand0=pos_sb[0:RG, 0:1],
        op1=nl.multiply, operand1=_NEG,
    )

    # ---- block-diagonal q^T: qTp[:, dt, r, c] = q[r0*G + c, dt*128 + p] if c // G == r else 0
    qTp = nl.ndarray((_P, ND, R, RG), dtype=q.dtype, buffer=nl.sbuf)
    nisa.memset(dst=qTp, value=0.0)
    for dt in range(ND):
        tq = nl.ndarray((_P, RG), dtype=q.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tq, data=q_sb[0:RG, dt * _P : (dt + 1) * _P])
        for ri in range(R):
            nisa.tensor_copy(dst=qTp[0:_P, dt, ri, ri * G : (ri + 1) * G], src=tq[0:_P, ri * G : (ri + 1) * G])

    # ---- scores S [RG, ctx] float32 (scaled + masked)
    S = nl.ndarray((RG, ctx), dtype=nl.float32, buffer=nl.sbuf)
    TPB = 4  # token tiles per PSUM bank
    cp = [0]
    for t0 in range(0, NT, TPB):
        t1 = min(NT, t0 + TPB)
        w = (t1 - t0) * _P
        s_ps = nl.ndarray((RG, TPB * _P), dtype=nl.float32, buffer=nl.psum)
        for ri in range(R):
            KT = nl.ndarray((_P, ND, TPB * _P), dtype=k_cache.dtype, buffer=nl.sbuf)
            for dt in range(ND):
                tp = nl.ndarray((_P, TPB * _P), dtype=k_cache.dtype, buffer=nl.psum)
                for t in range(t0, t1):
                    nisa.nc_transpose(dst=tp[0:_P, (t - t0) * _P : (t - t0 + 1) * _P],
                                      data=K_all[0:_P, ri, t, dt * _P : (dt + 1) * _P])
                cp[0] += 1
                nisa.tensor_copy(dst=KT[0:_P, dt, 0:w], src=tp[0:_P, 0:w],
                                 engine=nisa.engine.vector)
            for dt in range(ND):
                nisa.nc_matmul(
                    dst=s_ps[0:RG, 0:w],
                    stationary=qTp[0:_P, dt, ri, 0:RG],
                    moving=KT[0:_P, dt, 0:w],
                    accumulate=not (ri == 0 and dt == 0),
                )
        # S = s * scale + madd
        nisa.scalar_tensor_tensor(
            dst=S[0:RG, t0 * _P : t0 * _P + w], data=s_ps[0:RG, 0:w], op0=nl.multiply, operand0=scale,
            op1=nl.add, operand1=madd[0:RG, t0 * _P : t0 * _P + w],
        )

    # ---- softmax over ctx (all requests at once)
    mx = nl.ndarray((RG, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mx, op=nl.maximum, data=S, axis=(1,), negate=True)
    E = nl.ndarray((RG, ctx), dtype=nl.float32, buffer=nl.sbuf)
    ssum = nl.ndarray((RG, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(
        dst=E, op=nl.exp, data=S, bias=mx, scale=1.0,
        reduce_op=nl.add, reduce_res=ssum, reduce_cmd=nisa.reduce_cmd.reset_reduce,
    )
    rs = nl.ndarray((RG, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rs, data=ssum)
    Pb = nl.ndarray((RG, ctx), dtype=v_cache.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=Pb, data=E, op0=nl.multiply, operand0=rs[0:RG, 0:1])

    # ---- P^T tiles [128 tok, NT, RG]
    PT = nl.ndarray((_P, NT, RG), dtype=v_cache.dtype, buffer=nl.sbuf)
    for t0 in range(0, NT, 8):
        t1 = min(NT, t0 + 8)
        tp = nl.ndarray((_P, 8, RG + RG % 2), dtype=v_cache.dtype, buffer=nl.psum)
        for t in range(t0, t1):
            nisa.nc_transpose(dst=tp[0:_P, t - t0, 0:RG], data=Pb[0:RG, t * _P : (t + 1) * _P])
        nisa.tensor_copy(dst=PT[0:_P, t0:t1, 0:RG], src=tp[0:_P, 0 : t1 - t0, 0:RG])

    # ---- out_r = P_r @ V_r
    for ri in range(R):
        o_ps = nl.ndarray((G, d), dtype=nl.float32, buffer=nl.psum)
        for t in range(NT):
            nisa.nc_matmul(dst=o_ps, stationary=PT[0:_P, t, ri * G : (ri + 1) * G],
                           moving=V_all[0:_P, ri, t, 0:d], accumulate=(t > 0))
        o_sb = nl.ndarray((G, d), dtype=q.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o_sb, src=o_ps, engine=nisa.engine.vector)
        nisa.dma_copy(dst=out[(r0 + ri) * G : (r0 + ri + 1) * G, 0:d], src=o_sb, **nxt())
    return out


def _tok_order(ctx: int, BS: int, device) -> Tensor:
    """v2: token position of score column ``c = t * 128 + p`` (tile t, partition p):
    page ``t // (BS/128)``, token ``p * (BS/128) + t % (BS/128)`` of the page."""
    tpb = BS // _P
    c = torch.arange(ctx, device=device, dtype=torch.int32)
    t, p = c // _P, c % _P
    return ((t // tpb) * BS + p * tpb + t % tpb).to(torch.float32).view(1, ctx)


def attn_decode_b(q, k_cache, v_cache, blocks, pos, scale: float) -> Tensor:
    """``q`` ``[n, G, d]``, caches ``[num_blocks, BS, d]`` (current token already written),
    ``blocks`` ``[n, nblk]``, ``pos`` ``[n]``. Returns ``[n, G, d]``."""
    n, G, d = q.shape
    ctx = blocks.shape[1] * k_cache.shape[1]
    out = wrap_nki(_attn_decode_b_kernel)[2](
        q=q.reshape(n * G, d).contiguous(),
        k_cache=k_cache,
        v_cache=v_cache,
        blocks=blocks.to(torch.int32).contiguous(),
        pos=pos.to(torch.float32).reshape(n, 1).expand(n, G).reshape(n * G, 1).contiguous(),
        tok_idx=(
            _tok_order(ctx, k_cache.shape[1], q.device)
            if _V2
            else torch.arange(ctx, device=q.device, dtype=torch.float32).view(1, ctx)
        ),
        scale=float(scale),
        G=G,
    )
    return out.view(n, G, d)
