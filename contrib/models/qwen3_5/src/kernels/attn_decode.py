"""Decode attention over the paged KV cache (one KV head per rank).

For every request: scores of its query heads against the cached keys of its
block table (positions ``< pos``), plus its own new key, softmax, then the
weighted sum of the cached values and the new value. The cached pages are read
with one hardware-DGE DMA per (block, 128-token tile), so no gathered copy of the
context is materialised in HBM.

Same arithmetic as ``Qwen3_5Attention.forward_decode``: bf16 q/k products
accumulated in float32 (the torch path multiplies the same bf16 values in
float32), float32 softmax, probabilities cast to bf16 for the value product,
float32 accumulation, bf16 output. Masked positions get probability exactly 0;
the runner keeps unwritten KV slots zero, so they contribute nothing.
"""

import torch
from torch import Tensor

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

_P = 128
_NEG = -3.0e38

import os as _os

# Experiment (QWEN3_5_ATTN_COPY_ENG=split): the PSUM -> SBUF copies of the K and P transposes
# alternate between the Vector and Scalar engines instead of the compiler's choice (mostly the
# vector engine, which this kernel saturates at batch 16). Same values.
_SPLIT = _os.environ.get("QWEN3_5_ATTN_COPY_ENG") == "split"
_ENGS = [nisa.engine.vector, nisa.engine.scalar]
# Experiment (QWEN3_5_ATTN_PAGE_Q): queues of the page DMAs. Default: round-robin over the GpSimd
# (software DGE), Sync and Scalar queues; "hw": Sync and Scalar only; "sync": Sync only.
_PAGE_Q = _os.environ.get("QWEN3_5_ATTN_PAGE_Q", "")  # GpSimd cannot read PSUM
_ci = [0]


def _copy(dst, src):
    if _SPLIT:
        _ci[0] += 1
        nisa.tensor_copy(dst=dst, src=src, engine=_ENGS[_ci[0] % 2])
    else:
        nisa.tensor_copy(dst=dst, src=src)


@nki.jit
def _attn_decode_kernel(
    q: Tensor,
    k_cur: Tensor,
    v_cur: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    blocks: Tensor,
    pos: Tensor,
    scale: float,
    G: int,
):
    """
    Args:
        q: ``[n * G, d]`` bf16, query heads of each request (normed, rotated).
        k_cur, v_cur: ``[n, d]`` bf16, this step's key / value.
        k_cache, v_cache: ``[num_blocks, BS, d]`` bf16 pages.
        blocks: ``[n, nblk]`` int32 page ids (invalid entries already the null page).
        pos: ``[n, 1]`` float32, the position of this step's token (cached keys < pos).
        scale: softmax scale.
        G: query heads per request.

    Returns:
        ``[n * G, d]`` bf16 attention output.
    """
    _, n_prgs, prg_id = get_verified_program_sharding_info("attn_decode", (0, 1), 2)
    n, nblk = blocks.shape
    _, BS, d = k_cache.shape
    ND = d // _P
    ctx = nblk * BS
    NT = ctx // _P  # 128-token tiles
    L = ctx + 1  # + this step's token

    out = nl.ndarray((n * G, d), dtype=q.dtype, buffer=nl.shared_hbm)

    # Work split over the two logical cores: whole requests when there are several,
    # else the query heads of the single request.
    if n_prgs == 1:
        reqs = list(range(n))
        h0, gh = 0, G
    elif n % 2 == 0:
        reqs = list(range(prg_id * (n // 2), (prg_id + 1) * (n // 2)))
        h0, gh = 0, G
    else:
        reqs = list(range(n))
        gh = G // 2
        h0 = prg_id * gh

    blk_sb = nl.ndarray((n, nblk), dtype=blocks.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=blk_sb, src=blocks)

    # Token index along the free axis, the same on every query-head partition.
    idx_i = nl.ndarray((gh, ctx), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=idx_i, pattern=[[1, ctx]], offset=0, channel_multiplier=0)
    idx_f = nl.ndarray((gh, ctx), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx_f, src=idx_i)

    for ri, r in enumerate(reqs):
        # Spread the page DMAs over the DMA queues round-robin.
        qi = [ri]

        def nxt():
            qi[0] += 1
            if _PAGE_Q == "hw":  # the two hardware DGE queues only (Sync, Scalar)
                return dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync if qi[0] % 2 else nisa.engine.scalar)
            if _PAGE_Q == "sync":
                return dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
            m = qi[0] % 3
            if m == 0:
                return dict(dge_mode=nisa.dge_mode.swdge)
            return dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync if m == 1 else nisa.engine.scalar)
        # ---- cached K / V: [128 tok, NT, d], token t*128 + p at partition p of tile t
        K_sb = nl.ndarray((_P, NT, d), dtype=k_cache.dtype, buffer=nl.sbuf)
        V_sb = nl.ndarray((_P, NT, d), dtype=v_cache.dtype, buffer=nl.sbuf)
        if BS % _P == 0:
            # one DMA per page and cache: its BS // 128 tiles in one go
            TPB_ = BS // _P
            for j in range(nblk):
                sel = blk_sb[r : r + 1, j : j + 1]
                for dst_t, src_t in ((K_sb, k_cache), (V_sb, v_cache)):
                    nisa.dma_copy(
                        dst=dst_t[0:_P, j * TPB_ : (j + 1) * TPB_, 0:d],
                        src=src_t.ap(
                            pattern=[[d, _P], [_P * d, TPB_], [1, d]], offset=0, scalar_offset=sel, indirect_dim=0
                        ),
                        **nxt(),
                    )
        else:
            for t in range(NT):
                tok0 = t * _P
                while tok0 < (t + 1) * _P:
                    j = tok0 // BS
                    off = tok0 - j * BS
                    cnt = min(BS - off, (t + 1) * _P - tok0)
                    p0 = tok0 - t * _P
                    sel = blk_sb[r : r + 1, j : j + 1]
                    nisa.dma_copy(
                        dst=K_sb[p0 : p0 + cnt, t, 0:d],
                        src=k_cache.ap(pattern=[[d, cnt], [1, d]], offset=off * d, scalar_offset=sel, indirect_dim=0),
                        **nxt(),
                    )
                    nisa.dma_copy(
                        dst=V_sb[p0 : p0 + cnt, t, 0:d],
                        src=v_cache.ap(pattern=[[d, cnt], [1, d]], offset=off * d, scalar_offset=sel, indirect_dim=0),
                        **nxt(),
                    )
                    tok0 += cnt

        # ---- q^T, k_cur^T: [128 (d), ND, gh] / [128, ND, 1]
        q_sb = nl.ndarray((gh, d), dtype=q.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=q_sb, src=q[r * G + h0 : r * G + h0 + gh, 0:d])
        kc_sb = nl.ndarray((1, d), dtype=k_cur.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=kc_sb, src=k_cur[r : r + 1, 0:d])
        vc_sb = nl.ndarray((1, d), dtype=v_cur.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=vc_sb, src=v_cur[r : r + 1, 0:d])
        qT = nl.ndarray((_P, ND, gh), dtype=q.dtype, buffer=nl.sbuf)
        kcT = nl.ndarray((_P, ND, 1), dtype=k_cur.dtype, buffer=nl.sbuf)
        for dt in range(ND):
            tq = nl.ndarray((_P, gh), dtype=q.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tq, data=q_sb[0:gh, dt * _P : (dt + 1) * _P])
            nisa.tensor_copy(dst=qT[0:_P, dt, 0:gh], src=tq)
            tk = nl.ndarray((_P, 1), dtype=k_cur.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tk, data=kc_sb[0:1, dt * _P : (dt + 1) * _P])
            nisa.tensor_copy(dst=kcT[0:_P, dt, 0:1], src=tk)

        # ---- scores [gh, L] (float32, scaled)
        S = nl.ndarray((gh, L), dtype=nl.float32, buffer=nl.sbuf)
        TPB = 4  # token tiles per PSUM bank (4 x 128 float32)
        for t0 in range(0, NT, TPB):
            t1 = min(NT, t0 + TPB)
            KT = nl.ndarray((_P, ND, TPB * _P), dtype=k_cache.dtype, buffer=nl.sbuf)
            for t in range(t0, t1):
                for dt in range(ND):
                    tp = nl.ndarray((_P, _P), dtype=k_cache.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=K_sb[0:_P, t, dt * _P : (dt + 1) * _P])
                    _copy(KT[0:_P, dt, (t - t0) * _P : (t - t0 + 1) * _P], tp)
            s_ps = nl.ndarray((gh, TPB * _P), dtype=nl.float32, buffer=nl.psum)
            for dt in range(ND):
                nisa.nc_matmul(
                    dst=s_ps[0:gh, 0 : (t1 - t0) * _P],
                    stationary=qT[0:_P, dt, 0:gh],
                    moving=KT[0:_P, dt, 0 : (t1 - t0) * _P],
                )
            nisa.tensor_scalar(
                dst=S[0:gh, t0 * _P : t1 * _P], data=s_ps[0:gh, 0 : (t1 - t0) * _P],
                op0=nl.multiply, operand0=scale,
            )
        sc_ps = nl.ndarray((gh, 1), dtype=nl.float32, buffer=nl.psum)
        for dt in range(ND):
            nisa.nc_matmul(dst=sc_ps, stationary=qT[0:_P, dt, 0:gh], moving=kcT[0:_P, dt, 0:1])
        nisa.tensor_scalar(dst=S[0:gh, ctx : ctx + 1], data=sc_ps, op0=nl.multiply, operand0=scale)

        # ---- mask cached positions >= pos: add 0 or _NEG
        pos_sb = nl.ndarray((gh, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pos_sb, src=pos.ap(pattern=[[0, gh], [1, 1]], offset=r))
        madd = nl.ndarray((gh, ctx), dtype=nl.float32, buffer=nl.sbuf)
        # (idx >= pos) * _NEG
        nisa.tensor_scalar(
            dst=madd, data=idx_f, op0=nl.greater_equal, operand0=pos_sb[0:gh, 0:1],
            op1=nl.multiply, operand1=_NEG,
        )
        nisa.tensor_tensor(dst=S[0:gh, 0:ctx], data1=S[0:gh, 0:ctx], data2=madd, op=nl.add)

        # ---- softmax over L
        mx = nl.ndarray((gh, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=S, axis=(1,), negate=True)
        E = nl.ndarray((gh, L), dtype=nl.float32, buffer=nl.sbuf)
        ssum = nl.ndarray((gh, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=E, op=nl.exp, data=S, bias=mx, scale=1.0,
            reduce_op=nl.add, reduce_res=ssum, reduce_cmd=nisa.reduce_cmd.reset_reduce,
        )
        Pb = nl.ndarray((gh, L), dtype=v_cache.dtype, buffer=nl.sbuf)
        rs = nl.ndarray((gh, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rs, data=ssum)
        nisa.tensor_scalar(dst=Pb, data=E, op0=nl.multiply, operand0=rs[0:gh, 0:1])

        # ---- out = P @ [V; v_cur]
        o_ps = nl.ndarray((gh, d), dtype=nl.float32, buffer=nl.psum)
        for t in range(NT):
            tp = nl.ndarray((_P, gh), dtype=v_cache.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=Pb[0:gh, t * _P : (t + 1) * _P])
            PT = nl.ndarray((_P, gh), dtype=v_cache.dtype, buffer=nl.sbuf)
            _copy(PT, tp)
            nisa.nc_matmul(dst=o_ps, stationary=PT, moving=V_sb[0:_P, t, 0:d], accumulate=(t > 0))
        tpc = nl.ndarray((1, gh), dtype=v_cache.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tpc, data=Pb[0:gh, ctx : ctx + 1])
        PTc = nl.ndarray((1, gh), dtype=v_cache.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=PTc, src=tpc)
        nisa.nc_matmul(dst=o_ps, stationary=PTc, moving=vc_sb, accumulate=True)
        o_sb = nl.ndarray((gh, d), dtype=q.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o_sb, src=o_ps)
        nisa.dma_copy(dst=out[r * G + h0 : r * G + h0 + gh, 0:d], src=o_sb)
    return out


def attn_decode(q, k_cur, v_cur, k_cache, v_cache, blocks, pos, scale: float) -> Tensor:
    """``q`` ``[n, G, d]``, ``k_cur``/``v_cur`` ``[n, d]``, caches ``[num_blocks, BS, d]``,
    ``blocks`` ``[n, nblk]``, ``pos`` ``[n]``. Returns ``[n, G, d]``."""
    n, G, d = q.shape
    out = wrap_nki(_attn_decode_kernel)[2](
        q=q.reshape(n * G, d).contiguous(),
        k_cur=k_cur.contiguous(),
        v_cur=v_cur.contiguous(),
        k_cache=k_cache,
        v_cache=v_cache,
        blocks=blocks.to(torch.int32).contiguous(),
        pos=pos.to(torch.float32).reshape(n, 1).contiguous(),
        scale=float(scale),
        G=G,
    )
    return out.view(n, G, d)
