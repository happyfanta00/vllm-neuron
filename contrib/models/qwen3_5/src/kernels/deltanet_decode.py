"""Gated-DeltaNet decode step on the recurrent-state pool, in place.

One decode step per (page, value head), with the state ``S`` ([dk, dv] float32)
read from its page into SBUF and written back to the same page, in the order of
``recurrent_gated_delta_rule_step`` (float32 throughout):

    S'      = e^g * S
    delta   = (v - k^T S') * beta        (k^T S' on the Tensor Engine, over dk)
    S_new   = S' + k delta^T             (outer product on the Tensor Engine)
    out     = q^T S_new

The kernel steps every page 1..P-1 of the dedicated pool (one page per batch
slot), in page order, so all its DMAs have static addresses; the caller maps
requests to pages. A page no request uses this step comes with ``e^g = 1`` and
``v = beta = 0`` and its own conv rows, so it is written back unchanged.

Page layout (see ``Qwen3_5GatedDeltaNet``): a page is ``[conv | rec | pad]``
float32 rows of 128 laid over half A then half B; ``rec`` is ``[H, dk, dv]``.
The two logical cores take half of the value heads each.
"""

import torch
from torch import Tensor

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

_R = 128  # floats per page row; also dk == dv == 128


def _head_runs(h0, h1, crow, rows):
    """Split heads [h0, h1) into DMA runs ``(half, j0, j1, k0, k1, row0)``.

    A run covers local heads j0..j1-1 (relative to h0) and key rows k0..k1-1 of
    each, starting at page-half row ``row0`` (row of head j0, key row k0).
    """
    runs = []
    h = h0
    while h < h1:
        start = crow + h * _R  # page row of (h, k=0)
        if start + _R <= rows:  # wholly in half A: extend over following heads in A
            j = h
            while j + 1 < h1 and crow + (j + 1) * _R + _R <= rows:
                j += 1
            runs.append((0, h - h0, j + 1 - h0, 0, _R, start))
            h = j + 1
        elif start >= rows:  # wholly in half B
            j = h
            while j + 1 < h1:
                j += 1
            runs.append((1, h - h0, j + 1 - h0, 0, _R, start - rows))
            h = j + 1
        else:  # straddles the halves
            kk = rows - start
            runs.append((0, h - h0, h - h0 + 1, 0, kk, start))
            runs.append((1, h - h0, h - h0 + 1, kk, _R, 0))
            h += 1
    return runs


@nki.jit
def _deltanet_decode_kernel(
    state_a: Tensor,
    state_b: Tensor,
    q: Tensor,
    k: Tensor,
    k_rows: Tensor,
    v: Tensor,
    beta: Tensor,
    eg: Tensor,
    conv_new: Tensor,
    vec_outer: int,
    rec_row0: int = -1,
):
    """One decode step for EVERY page 1..P-1 of the pool, in page order (static DMA).

    Args:
        state_a, state_b: ``[P, rows, 128]`` float32 page halves (updated in place).
        q, k: ``[Np * H, 128]`` float32 per page (Np = P - 1; q scaled by dk^-0.5).
        k_rows: ``[Np, H * 128]`` float32, the same k as one row per page.
        v: ``[Np, H * 128]`` float32.
        beta: ``[Np, H * 128]`` float32, ``beta`` broadcast over dv.
        eg: ``[Np, H]`` float32, ``e^g``.
        conv_new: ``[Np, crow, 128]`` float32, the conv window rows (page rows 0..crow).

    A page no request uses this step comes with ``e^g = 1`` and ``v = beta = 0``
    (and its own conv rows), which writes it back unchanged.

    Returns:
        ``(out [Np, H * 128] float32, state_a, state_b)``.
    """
    _, n_prgs, prg_id = get_verified_program_sharding_info("deltanet_decode", (0, 1), 2)
    _, rows, r = state_a.shape
    n = eg.shape[0]
    H = eg.shape[1]
    crow = conv_new.shape[1]
    # value heads of this core: an uneven split when H is odd (TP16 of 27B: 3 heads, 2 + 1)
    Hc = H // n_prgs + (1 if prg_id < H % n_prgs else 0)
    h0 = prg_id * (H // n_prgs) + min(prg_id, H % n_prgs)
    nbh = n * Hc
    F = Hc * _R  # floats per page in a row tensor, this core's heads

    out = nl.ndarray((n, H * _R), dtype=nl.float32, buffer=nl.shared_hbm)

    # ---- state pages 1..n -> S_sb [dk, bh, dv]
    S_sb = nl.ndarray((_R, nbh, _R), dtype=nl.float32, buffer=nl.sbuf)
    # the recurrent state starts at page row rec_row0 (right after the conv window by default;
    # Qwen3_5GatedDeltaNet.bind_state may align it so that no core's heads straddle the halves)
    runs = _head_runs(h0, h0 + Hc, crow if rec_row0 < 0 else rec_row0, rows)
    for b in range(n):
        for half, j0, j1, k0, k1, row0 in runs:
            src_t = state_a if half == 0 else state_b
            nisa.dma_copy(
                dst=S_sb[k0:k1, b * Hc + j0 : b * Hc + j1, 0:_R],
                src=src_t.ap(
                    pattern=[[_R, k1 - k0], [_R * _R, j1 - j0], [1, _R]],
                    offset=((b + 1) * rows + row0) * _R,
                ),
            )
    # ---- small operands
    qn = nl.ndarray((nbh, _R), dtype=nl.float32, buffer=nl.sbuf)
    kn = nl.ndarray((nbh, _R), dtype=nl.float32, buffer=nl.sbuf)
    for b in range(n):
        nisa.dma_copy(dst=qn[b * Hc : (b + 1) * Hc, 0:_R], src=q[b * H + h0 : b * H + h0 + Hc, 0:_R])
        nisa.dma_copy(dst=kn[b * Hc : (b + 1) * Hc, 0:_R], src=k[b * H + h0 : b * H + h0 + Hc, 0:_R])
    v_row = nl.ndarray((1, nbh * _R), dtype=nl.float32, buffer=nl.sbuf)
    b_row = nl.ndarray((1, nbh * _R), dtype=nl.float32, buffer=nl.sbuf)
    k_row = nl.ndarray((1, nbh * _R), dtype=nl.float32, buffer=nl.sbuf)
    for b in range(n):
        nisa.dma_copy(dst=v_row[0:1, b * F : (b + 1) * F], src=v[b : b + 1, h0 * _R : h0 * _R + F])
        nisa.dma_copy(dst=b_row[0:1, b * F : (b + 1) * F], src=beta[b : b + 1, h0 * _R : h0 * _R + F])
        nisa.dma_copy(dst=k_row[0:1, b * F : (b + 1) * F], src=k_rows[b : b + 1, h0 * _R : h0 * _R + F])
    # e^g replicated on every partition: eg_rep[p, bh] = eg[b, h0 + j]
    eg_rep = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
    for b in range(n):
        nisa.dma_copy(
            dst=eg_rep[0:_R, b * Hc : (b + 1) * Hc],
            src=eg.ap(pattern=[[0, _R], [1, Hc]], offset=b * H + h0),
        )

    # q, k with dk on the partitions: [dk, bh]
    qT_ps = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=qT_ps, data=qn)
    qT = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qT, src=qT_ps)
    kT_ps = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_transpose(dst=kT_ps, data=kn)
    kT = nl.ndarray((_R, nbh), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=kT, src=kT_ps)

    G = 4  # bh per PSUM bank (4 x 128 float32 = 2 KB)
    ngroups = (nbh + G - 1) // G

    # ---- S' = e^g * S (the baseline's order: decay first)
    for bh in range(nbh):
        nisa.tensor_scalar(
            dst=S_sb[0:_R, bh, 0:_R],
            data=S_sb[0:_R, bh, 0:_R],
            op0=nl.multiply,
            operand0=eg_rep[0:_R, bh : bh + 1],
        )

    # ---- kS = k^T S', one row per bh on partition 0
    ks_row = nl.ndarray((1, nbh * _R), dtype=nl.float32, buffer=nl.sbuf)
    for gi in range(ngroups):
        g0 = gi * G
        g1 = min(nbh, g0 + G)
        ks_ps = nl.ndarray((1, G * _R), dtype=nl.float32, buffer=nl.psum)
        for bh in range(g0, g1):
            nisa.nc_matmul(
                dst=ks_ps[0:1, (bh - g0) * _R : (bh - g0 + 1) * _R],
                stationary=kT[0:_R, bh : bh + 1],
                moving=S_sb[0:_R, bh, 0:_R],
            )
        nisa.tensor_copy(dst=ks_row[0:1, g0 * _R : g1 * _R], src=ks_ps[0:1, 0 : (g1 - g0) * _R])

    # ---- delta = (v - kS') * beta
    tmp_row = nl.ndarray((1, nbh * _R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=tmp_row, data1=v_row, data2=ks_row, op=nl.subtract)
    d_row = nl.ndarray((1, nbh * _R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=d_row, data1=tmp_row, data2=b_row, op=nl.multiply)

    # ---- S_new = S' + k delta^T
    if vec_outer:
        # delta broadcast to every partition (a ones matmul, 4 bh per instruction),
        # then one multiply-add per bh on the vector engine with k as the scalar.
        ones_row = nl.ndarray((1, _R), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones_row, value=1.0)
        for gi in range(ngroups):
            g0 = gi * G
            g1 = min(nbh, g0 + G)
            db_ps = nl.ndarray((_R, G * _R), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(
                dst=db_ps[0:_R, 0 : (g1 - g0) * _R],
                stationary=ones_row[0:1, 0:_R],
                moving=d_row[0:1, g0 * _R : g1 * _R],
            )
            for bh in range(g0, g1):
                nisa.scalar_tensor_tensor(
                    dst=S_sb[0:_R, bh, 0:_R],
                    data=db_ps[0:_R, (bh - g0) * _R : (bh - g0 + 1) * _R],
                    op0=nl.multiply,
                    operand0=kT[0:_R, bh : bh + 1],
                    op1=nl.add,
                    operand1=S_sb[0:_R, bh, 0:_R],
                )
    else:
        for gi in range(ngroups):
            g0 = gi * G
            g1 = min(nbh, g0 + G)
            op_ps = nl.ndarray((_R, G * _R), dtype=nl.float32, buffer=nl.psum)
            for bh in range(g0, g1):
                nisa.nc_matmul(
                    dst=op_ps[0:_R, (bh - g0) * _R : (bh - g0 + 1) * _R],
                    stationary=k_row[0:1, bh * _R : (bh + 1) * _R],
                    moving=d_row[0:1, bh * _R : (bh + 1) * _R],
                )
            for bh in range(g0, g1):
                nisa.tensor_tensor(
                    dst=S_sb[0:_R, bh, 0:_R],
                    data1=S_sb[0:_R, bh, 0:_R],
                    data2=op_ps[0:_R, (bh - g0) * _R : (bh - g0 + 1) * _R],
                    op=nl.add,
                )

    # ---- out = q^T S_new
    o_row = nl.ndarray((1, nbh * _R), dtype=nl.float32, buffer=nl.sbuf)
    for gi in range(ngroups):
        g0 = gi * G
        g1 = min(nbh, g0 + G)
        o_ps = nl.ndarray((1, G * _R), dtype=nl.float32, buffer=nl.psum)
        for bh in range(g0, g1):
            nisa.nc_matmul(
                dst=o_ps[0:1, (bh - g0) * _R : (bh - g0 + 1) * _R],
                stationary=qT[0:_R, bh : bh + 1],
                moving=S_sb[0:_R, bh, 0:_R],
            )
        nisa.tensor_copy(dst=o_row[0:1, g0 * _R : g1 * _R], src=o_ps[0:1, 0 : (g1 - g0) * _R])
    for b in range(n):
        nisa.dma_copy(dst=out[b : b + 1, h0 * _R : h0 * _R + F], src=o_row[0:1, b * F : (b + 1) * F])

    # ---- S_new -> pages, conv window -> page rows [0, crow) (core 0)
    for b in range(n):
        for half, j0, j1, k0, k1, row0 in runs:
            dst_t = state_a if half == 0 else state_b
            nisa.dma_copy(
                dst=dst_t.ap(
                    pattern=[[_R, k1 - k0], [_R * _R, j1 - j0], [1, _R]],
                    offset=((b + 1) * rows + row0) * _R,
                ),
                src=S_sb[k0:k1, b * Hc + j0 : b * Hc + j1, 0:_R],
            )
        if n_prgs == 1 or prg_id == 0:
            nisa.dma_copy(
                dst=state_a.ap(pattern=[[_R, crow], [1, _R]], offset=(b + 1) * rows * _R),
                src=conv_new[b, 0:crow, 0:_R],
            )
    return out, state_a, state_b


def deltanet_decode_step(state_a, state_b, q, k, v, beta, eg, conv_new, vec_outer: bool = False,
                         rec_row0: int = -1) -> Tensor:
    """See ``_deltanet_decode_kernel``. Per page 1..P-1: ``q``/``k``/``v``/``beta`` ``[Np, H, 128]``, ``eg`` ``[Np, H]``."""
    n, H, R = q.shape
    out, _, _ = wrap_nki(_deltanet_decode_kernel)[2](
        state_a=state_a,
        state_b=state_b,
        q=q.reshape(n * H, R).contiguous(),
        k=k.reshape(n * H, R).contiguous(),
        k_rows=k.reshape(n, H * R).contiguous(),
        v=v.reshape(n, H * R).contiguous(),
        beta=beta.reshape(n, H * R).contiguous(),
        eg=eg.contiguous(),
        conv_new=conv_new.contiguous(),
        vec_outer=int(vec_outer),
        rec_row0=int(rec_row0),
    )
    return out.view(n, H, R)
