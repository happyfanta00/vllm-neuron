"""Decode attention over the paged KV cache, visiting only the pages in use (one KV head per rank).

``attn_decode.py`` reads, transposes and multiplies every page of the block table (max_model_len
/ block_size of them, 8 at 2048 / 256) and masks the unused ones afterwards; at the benchmark's
contexts (~1100-1200 tokens) half of that work is masked away. Here the page loop runs on the
device with a runtime bound (``nl.fori_loop``): the most pages any request of the batch uses (``nb_max``).

Work split at LNC=2: core c takes the requests r0.. (R of them, about n / 2). Each page
iteration handles page j of all R requests (static inner loop, so their chains overlap). The
softmax is online (running max, sum and output per row), on the R * G rows of the core's query
heads at once: every request's query heads have their own rows, and its score matmuls use a
stationary operand that is zero outside those rows, so all requests' scores accumulate into one
[R G, 256] PSUM tile. The value products use the transposed probabilities with the other
requests' columns zeroed the same way.

Arithmetic: bf16 q / k products accumulated in float32, float32 online softmax (exp of the
scores minus the running max), probabilities cast to bf16 for the value product, float32
accumulation, the sum division at the end, bf16 output. Positions >= pos get probability 0 (the
cached keys are positions < pos; this step's key is added last).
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

# Pages per loop iteration (QWEN3_5_ATTN_DYN_U): the iterations of the device loop do not
# overlap, so each handles U pages of every request.
PAGES_PER_ITER = int(_os.environ.get("QWEN3_5_ATTN_DYN_U", "2"))
# Timing experiment only (wrong results): QWEN3_5_ATTN_DYN_NOV=1 uses the K page as the V page.
_NOV = _os.environ.get("QWEN3_5_ATTN_DYN_NOV") == "1"


@nki.jit
def _attn_decode_dyn_kernel(q, k_cur, v_cur, k_cache, v_cache, blocks_t, pos, nb_max, scale: float, G: int, U: int,
                            k_t: bool = False):
    """
    Args:
        q: [n * G, d] bf16, query heads of each request (normed, rotated).
        k_cur, v_cur: [n, d] bf16, this step's key / value.
        k_cache, v_cache: [num_blocks, BS, d] bf16 pages (BS a multiple of 128).
        blocks_t: [nblk, n] int32, the block table transposed (invalid entries the null page).
        pos: [n, 1] float32, the position of this step's token (cached keys < pos).
        nb_max: [1, 1] int32, iterations: ceil(the most pages a request uses / U).
        k_t: the K pages hold K transposed, [num_blocks, d, BS] (no PE transposes).
        scale: softmax scale. G: query heads per request. U: pages per iteration (blocks_t has
            U - 1 extra rows of the null page, so the last iteration may run past nblk).

    Returns:
        [n * G, d] bf16.
    """
    _, n_prgs, c = get_verified_program_sharding_info("attn_decode_dyn", (0, 1), 2)
    nblk_pad, n = blocks_t.shape
    _, BS, d = v_cache.shape
    ND = d // _P
    TPB = BS // _P  # 128-token tiles per page
    f32, bf16 = nl.float32, k_cache.dtype
    out = nl.ndarray((n * G, d), dtype=q.dtype, buffer=nl.shared_hbm)

    R = n // n_prgs + (1 if c < n % n_prgs else 0)
    r0 = c * (n // n_prgs) + min(c, n % n_prgs)
    if R == 0:
        return out
    RG = R * G

    # ---- per-core constants: masked query operands, row positions, column masks
    q_sb = nl.ndarray((RG, d), dtype=q.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_sb, src=q[r0 * G:(r0 + R) * G, 0:d])
    qT = nl.ndarray((_P, ND, RG), dtype=bf16, buffer=nl.sbuf)
    for dt in range(ND):
        tq = nl.ndarray((_P, RG), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tq, data=q_sb[0:RG, dt * _P:(dt + 1) * _P])
        nisa.tensor_copy(dst=qT[0:_P, dt, 0:RG], src=tq)
    # qTm[:, dt, i, :]: request i's query columns, zero elsewhere
    qTm = nl.ndarray((_P, ND, R, RG), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=qTm, value=0.0)
    for i in range(R):
        for dt in range(ND):
            nisa.tensor_copy(dst=qTm[0:_P, dt, i, i * G:(i + 1) * G], src=qT[0:_P, dt, i * G:(i + 1) * G])
    # cmask[:, i, :]: 1 on request i's columns
    cmask = nl.ndarray((_P, R, RG), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=cmask, value=0.0)
    for i in range(R):
        nisa.memset(dst=cmask[0:_P, i, i * G:(i + 1) * G], value=1.0)
    # posrel[row] = pos of the row's request - 256 j (updated every page)
    posrel = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
    for i in range(R):
        nisa.dma_copy(dst=posrel[i * G:(i + 1) * G, 0:1], src=pos.ap(pattern=[[0, G], [1, 1]], offset=r0 + i))
    idx_i = nl.ndarray((RG, BS), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=idx_i, pattern=[[1, BS]], offset=0, channel_multiplier=0)
    idx_f = nl.ndarray((RG, BS), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=idx_f, src=idx_i)

    # ---- online softmax state
    m = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=m, value=_NEG)
    lsum = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=lsum, value=0.0)
    o = nl.ndarray((RG, d), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=o, value=0.0)

    # page counter j (int32 for the block-table row DMA, float32 to step it)
    j_f = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=j_f, value=0.0)
    j_i = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=j_i, src=j_f)
    nb_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nb_sb, src=nb_max)
    nb_reg = nisa.register_alloc()
    nisa.register_load(nb_reg, nb_sb)

    def _pages(_j):
        for _u in range(U):
            # page ids of page j of every request: blocks_t[j, :]
            pid = nl.ndarray((1, n), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=pid, src=blocks_t.ap(pattern=[[n, 1], [1, n]], offset=0, scalar_offset=j_i, indirect_dim=0))
            s_ps = nl.ndarray((RG, BS), dtype=f32, buffer=nl.psum)
            V_all = []
            for i in range(R):
                sel = pid[0:1, r0 + i:r0 + i + 1]
                if k_t:
                    # K^T page [d, BS]: d on the partitions, ND chunks of 128
                    KT = nl.ndarray((_P, ND, BS), dtype=bf16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=KT, src=k_cache.ap(pattern=[[BS, _P], [_P * BS, ND], [1, BS]], offset=0,
                                                         scalar_offset=sel, indirect_dim=0),
                                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                else:
                    K_pg = nl.ndarray((_P, TPB, d), dtype=bf16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=K_pg, src=k_cache.ap(pattern=[[d, _P], [_P * d, TPB], [1, d]], offset=0,
                                                           scalar_offset=sel, indirect_dim=0),
                                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)
                if _NOV and not k_t:
                    V_pg = K_pg
                else:
                    V_pg = nl.ndarray((_P, TPB, d), dtype=bf16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=V_pg, src=v_cache.ap(pattern=[[d, _P], [_P * d, TPB], [1, d]], offset=0,
                                                           scalar_offset=sel, indirect_dim=0),
                                  dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
                V_all.append(V_pg)
                if not k_t:
                    KT = nl.ndarray((_P, ND, BS), dtype=bf16, buffer=nl.sbuf)
                    for t in range(TPB):
                        for dt in range(ND):
                            tp = nl.ndarray((_P, _P), dtype=bf16, buffer=nl.psum)
                            nisa.nc_transpose(dst=tp, data=K_pg[0:_P, t, dt * _P:(dt + 1) * _P])
                            nisa.tensor_copy(dst=KT[0:_P, dt, t * _P:(t + 1) * _P], src=tp)
                for dt in range(ND):
                    nisa.nc_matmul(dst=s_ps[0:RG, 0:BS], stationary=qTm[0:_P, dt, i, 0:RG], moving=KT[0:_P, dt, 0:BS],
                                   accumulate=not (i == 0 and dt == 0))
            # s = scale * scores + (idx >= posrel) * NEG
            madd = nl.ndarray((RG, BS), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=madd, data=idx_f, op0=nl.greater_equal, operand0=posrel[0:RG, 0:1],
                               op1=nl.multiply, operand1=_NEG)
            s = nl.ndarray((RG, BS), dtype=f32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=s, data=s_ps, op0=nl.multiply, operand0=scale, op1=nl.add, operand1=madd)
            mloc = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=mloc, op=nl.maximum, data=s, axis=(1,))
            mnew = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=mnew, data1=m, data2=mloc, op=nl.maximum)
            negm = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=negm, data=mnew, op0=nl.multiply, operand0=-1.0)
            alpha = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=alpha, op=nl.exp, data=m, bias=negm, scale=1.0)
            nisa.tensor_copy(dst=m, src=mnew)
            pb = nl.ndarray((RG, BS), dtype=bf16, buffer=nl.sbuf)
            psum_ = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
            nisa.activation(dst=pb, op=nl.exp, data=s, bias=negm, scale=1.0,
                            reduce_op=nl.add, reduce_res=psum_, reduce_cmd=nisa.reduce_cmd.reset_reduce)
            nisa.scalar_tensor_tensor(dst=lsum, data=lsum, op0=nl.multiply, operand0=alpha[0:RG, 0:1],
                                      op1=nl.add, operand1=psum_)
            # o = alpha * o + sum_i P_i @ V_i
            o_ps = nl.ndarray((RG, d), dtype=f32, buffer=nl.psum)
            for t in range(TPB):
                tpp = nl.ndarray((_P, RG), dtype=bf16, buffer=nl.psum)
                nisa.nc_transpose(dst=tpp, data=pb[0:RG, t * _P:(t + 1) * _P])
                PT = nl.ndarray((_P, RG), dtype=bf16, buffer=nl.sbuf)
                nisa.tensor_copy(dst=PT, src=tpp)
                for i in range(R):
                    PTm = nl.ndarray((_P, RG), dtype=bf16, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=PTm, data1=PT, data2=cmask[0:_P, i, 0:RG], op=nl.multiply)
                    nisa.nc_matmul(dst=o_ps[0:RG, 0:d], stationary=PTm, moving=V_all[i][0:_P, t, 0:d],
                                   accumulate=not (t == 0 and i == 0))
            nisa.scalar_tensor_tensor(dst=o, data=o, op0=nl.multiply, operand0=alpha[0:RG, 0:1], op1=nl.add, operand1=o_ps)
            # next page
            nisa.tensor_scalar(dst=posrel, data=posrel, op0=nl.add, operand0=float(-BS))
            nisa.tensor_scalar(dst=j_f, data=j_f, op0=nl.add, operand0=1.0)
            nisa.tensor_copy(dst=j_i, src=j_f)

    nl.fori_loop(0, nb_reg, _pages)

    # ---- this step's token: one more column for every row
    kc_sb = nl.ndarray((R, d), dtype=k_cur.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=kc_sb, src=k_cur[r0:r0 + R, 0:d])
    kcT = nl.ndarray((_P, ND, R), dtype=bf16, buffer=nl.sbuf)
    for dt in range(ND):
        tk = nl.ndarray((_P, R), dtype=bf16, buffer=nl.psum)
        nisa.nc_transpose(dst=tk, data=kc_sb[0:R, dt * _P:(dt + 1) * _P])
        nisa.tensor_copy(dst=kcT[0:_P, dt, 0:R], src=tk)
    sc_ps = nl.ndarray((RG, 1), dtype=f32, buffer=nl.psum)
    for i in range(R):
        for dt in range(ND):
            nisa.nc_matmul(dst=sc_ps[0:RG, 0:1], stationary=qTm[0:_P, dt, i, 0:RG], moving=kcT[0:_P, dt, i:i + 1],
                           accumulate=not (i == 0 and dt == 0))
    sc = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sc, data=sc_ps, op0=nl.multiply, operand0=scale)
    mnew = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=mnew, data1=m, data2=sc, op=nl.maximum)
    negm = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=negm, data=mnew, op0=nl.multiply, operand0=-1.0)
    alpha = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=alpha, op=nl.exp, data=m, bias=negm, scale=1.0)
    pc = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=pc, op=nl.exp, data=sc, bias=negm, scale=1.0)
    pcb = nl.ndarray((RG, 1), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pcb, src=pc)
    nisa.scalar_tensor_tensor(dst=lsum, data=lsum, op0=nl.multiply, operand0=alpha[0:RG, 0:1], op1=nl.add, operand1=pc)
    # o += p_cur * v_cur (per request): [1, RG] masked probabilities x v_cur row
    tpc = nl.ndarray((1, RG), dtype=bf16, buffer=nl.psum)
    nisa.nc_transpose(dst=tpc, data=pcb[0:RG, 0:1])
    pcT = nl.ndarray((1, RG), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pcT, src=tpc)
    oc_ps = nl.ndarray((RG, d), dtype=f32, buffer=nl.psum)
    for i in range(R):
        pcm = nl.ndarray((1, RG), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pcm, data1=pcT, data2=cmask[0:1, i, 0:RG], op=nl.multiply)
        vrow = nl.ndarray((1, d), dtype=bf16, buffer=nl.sbuf)  # (engine reads start at partition 0, 32, ..)
        nisa.dma_copy(dst=vrow, src=v_cur[r0 + i:r0 + i + 1, 0:d])
        nisa.nc_matmul(dst=oc_ps[0:RG, 0:d], stationary=pcm, moving=vrow, accumulate=(i > 0))
    nisa.scalar_tensor_tensor(dst=o, data=o, op0=nl.multiply, operand0=alpha[0:RG, 0:1], op1=nl.add, operand1=oc_ps)
    rs = nl.ndarray((RG, 1), dtype=f32, buffer=nl.sbuf)
    nisa.reciprocal(dst=rs, data=lsum)
    o_bf = nl.ndarray((RG, d), dtype=q.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=o_bf, data=o, op0=nl.multiply, operand0=rs[0:RG, 0:1])
    nisa.dma_copy(dst=out[r0 * G:(r0 + R) * G, 0:d], src=o_bf)
    return out


_wrapped = wrap_nki(_attn_decode_dyn_kernel)


def attn_decode_dyn(q, k_cur, v_cur, k_cache, v_cache, blocks, pos, scale: float, k_t: bool = False) -> Tensor:
    """Same interface as attn_decode.attn_decode: q [n, G, d], k_cur / v_cur [n, d], caches
    [num_blocks, BS, d] (K [num_blocks, d, BS] with k_t), blocks [n, nblk], pos [n]. Returns [n, G, d]."""
    n, G, d = q.shape
    BS = v_cache.shape[1]
    nblk = blocks.shape[1]
    pos_f = pos.to(torch.float32).reshape(n, 1)
    nb = torch.clamp((pos.to(torch.int64) + BS - 1) // BS, min=1, max=nblk)
    U = PAGES_PER_ITER
    it = ((nb.max() + U - 1) // U).to(torch.int32).reshape(1, 1)
    bt = blocks.to(torch.int32).t()
    if U > 1:  # null-page rows for the pages the last iteration runs past the table
        bt = torch.cat([bt, torch.zeros(U - 1, n, dtype=torch.int32, device=bt.device)], dim=0)
    out = _wrapped[2](
        q=q.reshape(n * G, d).contiguous(), k_cur=k_cur.contiguous(), v_cur=v_cur.contiguous(),
        k_cache=k_cache, v_cache=v_cache, blocks_t=bt.contiguous(),
        pos=pos_f.contiguous(), nb_max=it.contiguous(), scale=float(scale), G=G, U=U, k_t=bool(k_t),
    )
    return out.view(n, G, d)
