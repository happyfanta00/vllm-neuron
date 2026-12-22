"""Gated-DeltaNet decode step on the Model Runner V2 recurrent state cache ("v6p").

The arithmetic and the schedule are Agent2-run18's ``deltanet_decode_v6`` (fp32 throughout; a
head-group software pipeline: the PE computes the next group's k^T S / q^T S while Vector
finishes the current group; masked-k outer-product stationaries built while the state loads;
state pieces stored as soon as their heads are updated). What differs is the state access:

  * v6 stepped a small dedicated state pool in page order with static DMA addresses;
  * here the recurrent states live in the runner's page pool (any page id). Each row's state
    is loaded from its read page and stored to its write page by indirect DMA
    (``scalar_offset`` = the page id), in place in the cache carrier.

The recurrent state of a page is stored ``[dk, H, dv]`` (``Qwen3_5TextConfig.state_shapes``
with ``QWEN3_5_DN_DECODE_V6P``), so partition ``dk`` of a page reads ``H * dv`` contiguous
floats. Rows whose read page is not valid (cold or padded) read state 0: their k / q are
masked out of k^T S / q^T S and their decay is 0, so whatever the read page holds is replaced.
"""

import hashlib
import inspect
import os

import torch
from torch import Tensor

import nki
import nki.isa as nisa
import nki.language as nl

_R = 128
_G = int(os.environ.get("QWEN3_5_DN_V6_G", "4"))
_EARLY_STORE = os.environ.get("QWEN3_5_DN_V6_EARLY_STORE", "1") == "1"


@nki.jit
def _dn_decode_v6p(base, rid, wid, q, k, v, beta, eg, rv, num_pages, page_stride, rec_off, H):
    """
    Args:
        base: the state cache carrier (float32), viewed as ``[num_pages, page_stride]``;
            the recurrent state of page p is ``[dk, H, dv]`` at ``p * page_stride + rec_off``.
        rid, wid: ``[n, 1]`` int32 read / write page ids.
        q, k, v: ``[n * H, 128]`` float32 (q scaled by dk^-0.5, q and k l2-normalised).
        beta, eg, rv: ``[n, H]`` float32 (rv: 1 where the read state is valid, else 0).
    Returns ``(base, out [n * H, 128] float32)``.
    """
    from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

    _, n_prgs, prg_id = get_verified_program_sharding_info("dn_decode_v6p", (0, 1), 2)
    pages = base.reshape((num_pages, page_stride))
    n = rid.shape[0]
    out = nl.ndarray((n * H, _R), dtype=nl.float32, buffer=nl.shared_hbm)

    # (page, head) rows of this core, split at head granularity
    if n_prgs == 1:
        rb, re_ = 0, n * H
    else:
        half = (n * H + 1) // 2
        rb, re_ = (0, half) if prg_id == 0 else (half, n * H)
    nbh = re_ - rb
    if nbh <= 0:
        return base, out

    qi = [0]

    def hw():
        qi[0] += 1
        return dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync if qi[0] % 2 else nisa.engine.scalar)

    # page ids on partitions (row r at partition r)
    rid_sb = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf)
    wid_sb = nl.ndarray((n, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rid_sb, src=rid[0:n, 0:1])
    nisa.dma_copy(dst=wid_sb, src=wid[0:n, 0:1])

    # state DMA pieces: (row, first head, head count, local (row, head) index)
    pieces = []
    for r in range(rb // H, (re_ - 1) // H + 1):
        ha = max(0, rb - r * H)
        hb = min(H, re_ - r * H)
        if hb > ha:
            pieces.append((r, ha, hb - ha, r * H + ha - rb))

    # ---- state in: S_sb[dk, local (row, head), dv]
    S_sb = nl.ndarray((_R, nbh, _R), dtype=nl.float32, buffer=nl.sbuf)
    S2 = S_sb.reshape((_R, nbh * _R))
    for r, ha, nh, l0 in pieces:
        nisa.dma_copy(
            dst=S2[0:_R, l0 * _R : (l0 + nh) * _R],
            src=pages.ap(
                pattern=[[H * _R, _R], [1, nh * _R]],
                offset=rec_off + ha * _R,
                scalar_offset=rid_sb[r : r + 1, 0:1],
                indirect_dim=0,
            ),
            **hw(),
        )

    # ---- small operands, rows (row, head) on the partitions
    q_sb = nl.ndarray((nbh, _R), dtype=nl.float32, buffer=nl.sbuf)
    k_sb = nl.ndarray((nbh, _R), dtype=nl.float32, buffer=nl.sbuf)
    v_sb = nl.ndarray((nbh, _R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=q_sb, src=q[rb : rb + nbh, 0:_R], **hw())
    nisa.dma_copy(dst=k_sb, src=k[rb : rb + nbh, 0:_R], **hw())
    nisa.dma_copy(dst=v_sb, src=v[rb : rb + nbh, 0:_R], **hw())
    # e^g, beta and the read-valid mask replicated on every partition: [128, nbh]
    eg_rep = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=eg_rep, src=eg.ap(pattern=[[0, _R], [1, nbh]], offset=rb), **hw())
    b_rep = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_rep, src=beta.ap(pattern=[[0, _R], [1, nbh]], offset=rb), **hw())
    rv_rep = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rv_rep, src=rv.ap(pattern=[[0, _R], [1, nbh]], offset=rb), **hw())

    def tpose(src_sb):
        ps = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps, data=src_sb)
        dst = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=dst, src=ps)
        return dst

    kT = tpose(k_sb)
    qT = tpose(q_sb)
    vT = tpose(v_sb)
    # kq[dk, bh, 0] = k, kq[dk, bh, 1] = q, both zero where the read state is not valid
    kq = nl.ndarray((_R, nbh, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=kq[0:_R, 0:nbh, 0], data1=kT, data2=rv_rep, op=nl.multiply)
    nisa.tensor_tensor(dst=kq[0:_R, 0:nbh, 1], data1=qT, data2=rv_rep, op=nl.multiply)
    # decay of the read state: 0 where it is not valid
    egm = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=egm, data1=eg_rep, data2=rv_rep, op=nl.multiply)

    # q.k per head, replicated over the partitions: ones^T (q * k)
    qk = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=qk, data1=qT, data2=kT, op=nl.multiply)
    ones = nl.ndarray((_R, _R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    qk_ps = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=qk_ps, stationary=ones, moving=qk)
    qk_rep = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qk_rep, src=qk_ps)

    # identity [nbh, nbh]; kz[:, j, :] = k rows with only row j kept (outer-product stationaries)
    iota_p = nl.ndarray((nbh, nbh), dtype=nl.int32, buffer=nl.sbuf)
    nisa.iota(dst=iota_p, pattern=[[-1, nbh]], offset=0, channel_multiplier=1)  # p - j
    ident = nl.ndarray((nbh, nbh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ident, data=iota_p, op0=nl.equal, operand0=0)
    kz = nl.ndarray((nbh, nbh, _R), dtype=nl.float32, buffer=nl.sbuf)
    for j in range(nbh):
        nisa.tensor_scalar(dst=kz[0:nbh, j, 0:_R], data=k_sb, op0=nl.multiply, operand0=ident[0:nbh, j : j + 1])

    dT = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=dT, value=0.0)
    oT = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
    G = _G
    groups = [(g0, min(nbh, g0 + G)) for g0 in range(0, nbh, G)]

    def ksqs_group(g0, g1):
        gw = g1 - g0
        ps = nl.ndarray((_R, G, 2), dtype=nl.float32, buffer=nl.psum)
        for j in range(gw):
            bh = g0 + j
            nisa.nc_matmul(dst=ps[0:_R, j, 0:2], stationary=S_sb[0:_R, bh, 0:_R], moving=kq[0:_R, bh, 0:2])
        ks = nl.ndarray((_R, G, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ks[0:_R, 0:gw, 0:2], src=ps[0:_R, 0:gw, 0:2])
        # delta^T = (v^T - e^g ks^T) * beta ;  out^T = e^g qs^T + qk delta^T
        t1 = nl.ndarray((_R, G), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t1[0:_R, 0:gw], data1=ks[0:_R, 0:gw, 0], data2=egm[0:_R, g0:g1], op=nl.multiply)
        t2 = nl.ndarray((_R, G), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t2[0:_R, 0:gw], data1=vT[0:_R, g0:g1], data2=t1[0:_R, 0:gw], op=nl.subtract)
        nisa.tensor_tensor(dst=dT[0:_R, g0:g1], data1=t2[0:_R, 0:gw], data2=b_rep[0:_R, g0:g1], op=nl.multiply)
        t3 = nl.ndarray((_R, G), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t3[0:_R, 0:gw], data1=ks[0:_R, 0:gw, 1], data2=egm[0:_R, g0:g1], op=nl.multiply)
        t4 = nl.ndarray((_R, G), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=t4[0:_R, 0:gw], data1=qk_rep[0:_R, g0:g1], data2=dT[0:_R, g0:g1], op=nl.multiply)
        nisa.tensor_tensor(dst=oT[0:_R, g0:g1], data1=t3[0:_R, 0:gw], data2=t4[0:_R, 0:gw], op=nl.add)

    def update_group(g0, g1):
        gw = g1 - g0
        d_ps = nl.ndarray((nbh, _R), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=d_ps, data=dT)
        d_sb = nl.ndarray((nbh, _R), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=d_sb, src=d_ps)
        op_ps = nl.ndarray((_R, G * _R), dtype=nl.float32, buffer=nl.psum)
        for j in range(gw):
            bh = g0 + j
            nisa.nc_matmul(dst=op_ps[0:_R, j * _R : (j + 1) * _R], stationary=kz[0:nbh, bh, 0:_R], moving=d_sb)
        for j in range(gw):
            bh = g0 + j
            nisa.scalar_tensor_tensor(
                dst=S_sb[0:_R, bh, 0:_R],
                data=S_sb[0:_R, bh, 0:_R],
                op0=nl.multiply,
                operand0=egm[0:_R, bh : bh + 1],
                op1=nl.add,
                operand1=op_ps[0:_R, j * _R : (j + 1) * _R],
            )

    def store(pc):
        r, ha, nh, l0 = pc
        nisa.dma_copy(
            dst=pages.ap(
                pattern=[[H * _R, _R], [1, nh * _R]],
                offset=rec_off + ha * _R,
                scalar_offset=wid_sb[r : r + 1, 0:1],
                indirect_dim=0,
            ),
            src=S2[0:_R, l0 * _R : (l0 + nh) * _R],
            **hw(),
        )

    stored = set()
    ksqs_group(*groups[0])
    for gi in range(len(groups)):
        if gi + 1 < len(groups):
            ksqs_group(*groups[gi + 1])
        update_group(*groups[gi])
        if _EARLY_STORE:
            for pi, pc in enumerate(pieces):
                if pi not in stored and pc[3] + pc[2] <= groups[gi][1]:
                    store(pc)
                    stored.add(pi)

    o_ps = nl.ndarray((nbh, _R), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=o_ps, data=oT)
    o_sb = nl.ndarray((nbh, _R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o_sb, src=o_ps)
    nisa.dma_copy(dst=out[rb : rb + nbh, 0:_R], src=o_sb, **hw())

    for pi, pc in enumerate(pieces):
        if pi not in stored:
            store(pc)
    return base, out


_SHIMS: dict = {}


def prepare(num_pages: int, page_stride: int, rec_off: int, H: int):
    """Build the trace shim for one cache geometry (before graph capture: a shim cannot be
    created while Dynamo traces). The geometry is bound in a closure, as the V2 row kernels
    do, because the aliasing call takes no constant arguments; the name carries a digest of
    this file so an edited kernel never reuses a stale compiled graph."""
    key = (num_pages, page_stride, rec_off, H)
    if key in _SHIMS:
        return _SHIMS[key]
    import sys

    digest = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()[:12]

    def trace(base, rid, wid, q, k, v, beta, eg, rv):
        return _dn_decode_v6p(base, rid, wid, q, k, v, beta, eg, rv, num_pages, page_stride, rec_off, H)

    name = f"dn_decode_v6p_{num_pages}_{page_stride}_{rec_off}_{H}_{digest}"
    trace.__name__ = trace.__qualname__ = name
    _SHIMS[key] = nki.jit(mode="trace")(trace)
    return _SHIMS[key]


def deltanet_decode_v6p(base, geometry, rid, wid, q, k, v, beta, eg, rv) -> Tensor:
    """One decode step, the recurrent states updated in place in ``base``.

    ``q``/``k``/``v`` ``[n, H, 128]`` float32, ``beta``/``eg``/``rv`` ``[n, H]`` float32,
    ``rid``/``wid`` ``[n]`` page ids. Returns ``[n, H, 128]`` float32."""
    from libtorch_neuronx_lite.nki.nki_hop import nki_kernel_wrapper, wrap_nki

    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    n, H, R = q.shape
    shim = _SHIMS[geometry]
    caller = wrap_nki(shim)[get_logical_nc_config()]
    args = (
        base,
        rid.reshape(n, 1).to(torch.int32).contiguous(),
        wid.reshape(n, 1).to(torch.int32).contiguous(),
        q.reshape(n * H, R).contiguous(),
        k.reshape(n * H, R).contiguous(),
        v.reshape(n * H, R).contiguous(),
        beta.reshape(n, H).contiguous(),
        eg.reshape(n, H).contiguous(),
        rv.reshape(n, H).contiguous(),
    )
    res = nki_kernel_wrapper(
        kernel_idx=caller.kernel_idx,
        grid=caller.grid,
        backend_config="",
        operand_output_aliases={0: 0},
        args=args,
        arg_names=caller.kernel_arg_names,
        constant_args_key=-1,
    )
    return res[1].view(n, H, R)
