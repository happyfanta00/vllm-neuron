"""Prefill block output: ``all_reduce(x @ w)`` in one NKI kernel, the collective overlapped with the matmul.

The compiler's prefill graph runs each block's output projection and then the all-reduce of
its [T, H] bf16 partial over the TP group, one after the other: at TP8 (two devices) each
all-reduce of a 1024-token prefill takes ~205 us and none of them overlaps compute (~27 ms of
a 109.5 ms prefill, docs/multidevice_tp_analysis.md in vllm-neuron-opt). Here the tokens go
in chunks: when the projection of a chunk is done, its all-reduce starts, and the engines go
on with the next chunk.

Work split at LNC=2: core c computes output columns c * N / 2.. for all tokens, with its
weight columns resident in SBUF (loaded once, in K-tile order, so the first matmuls start
early). Per 128 tokens: PE transposes of x (K on partitions), then the matmuls (x^T as the
stationary operand, 512 weight columns moving, float32 PSUM, ascending K as the compiler),
rounded to bf16 and written to the chunk's shared collective source. One collective per
chunk sums over the ranks; each core copies its column half of the sum to the output.

The arithmetic is the compiler's: a float32 sum over K per output, rounded to bf16, then the
bf16 all-reduce.
"""

import os

import torch

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

_R = 128
_BANK = 512
# Tokens per all-reduce (a multiple of 128).
CHUNK = int(os.environ.get("QWEN3_5_PROJ_AR_CHUNK", "256"))
# SBUF bytes per partition the resident weight columns may take.
_W_BUDGET = 120 * 1024
# Timing experiment only: QWEN3_5_PROJ_AR_NOCC=1 replaces each collective by a local copy.
_NOCC = os.environ.get("QWEN3_5_PROJ_AR_NOCC") == "1"


def fits(T: int, K: int, N: int, n_cores: int = 2) -> bool:
    """Shapes the kernel takes: T, N / n_cores multiples of 128 (resp. 512 / n_cores), the weight
    columns of a core within _W_BUDGET per partition."""
    KT = (K + _R - 1) // _R
    Nc = N // n_cores
    return (T % _R == 0 and N % (n_cores * _R) == 0 and KT * Nc * 2 <= _W_BUDGET)


@nki.jit
def _proj_ar_kernel(x, w, replica_groups: tuple, chunk: int):
    """out [T, N] = all_reduce(x [T, K] @ w [K, N]) over ``replica_groups`` (bf16)."""
    c = nl.program_id(0)
    n_cores = nl.num_programs(0)
    T, K = x.shape
    _, N = w.shape
    Nc = N // n_cores
    n0 = c * Nc
    KT = (K + _R - 1) // _R
    rg = ReplicaGroup([list(replica_groups)])
    bf16, f32 = nl.bfloat16, nl.float32
    buf = nl.private_hbm if n_cores == 1 else nl.shared_hbm
    out = nl.ndarray((T, N), dtype=x.dtype, buffer=nl.shared_hbm)

    # resident weight columns of this core, K tile by K tile
    w_sb = nl.ndarray((_R, KT, Nc), dtype=w.dtype, buffer=nl.sbuf)
    for kt in range(KT):
        kp = min(_R, K - kt * _R)
        nisa.dma_copy(dst=w_sb[0:kp, kt, 0:Nc], src=w[kt * _R:kt * _R + kp, n0:n0 + Nc],
                      dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)

    n_chunks = (T + chunk - 1) // chunk
    for ci in range(n_chunks):
        t0 = ci * chunk
        tc = min(chunk, T - t0)
        src = nl.ndarray((tc, N), dtype=x.dtype, buffer=buf, name=f"par_src{ci}")
        dst = nl.ndarray((tc, N), dtype=x.dtype, buffer=buf, name=f"par_dst{ci}")
        for tb in range(t0, t0 + tc, _R):
            # x rows of this token block, transposed: [K (partitions), KT, 128 tokens]
            x_sb = nl.ndarray((_R, K), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=x_sb, src=x[tb:tb + _R, 0:K], dge_mode=nisa.dge_mode.hwdge,
                          engine=nisa.engine.scalar)
            xT = nl.ndarray((_R, KT, _R), dtype=x.dtype, buffer=nl.sbuf)
            for kt in range(KT):
                kp = min(_R, K - kt * _R)
                tp = nl.ndarray((_R, _R), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:kp, 0:_R], data=x_sb[0:_R, kt * _R:kt * _R + kp])
                nisa.tensor_copy(dst=xT[0:kp, kt, 0:_R], src=tp[0:kp, 0:_R])
            o_sb = nl.ndarray((_R, Nc), dtype=x.dtype, buffer=nl.sbuf)
            for b0 in range(0, Nc, _BANK):
                bw = min(_BANK, Nc - b0)
                ps = nl.ndarray((_R, _BANK), dtype=f32, buffer=nl.psum)
                for kt in range(KT):
                    kp = min(_R, K - kt * _R)
                    nisa.nc_matmul(dst=ps[0:_R, 0:bw], stationary=xT[0:kp, kt, 0:_R],
                                   moving=w_sb[0:kp, kt, b0:b0 + bw], accumulate=(kt > 0))
                nisa.tensor_copy(dst=o_sb[0:_R, b0:b0 + bw], src=ps[0:_R, 0:bw])
            nisa.dma_copy(dst=src[tb - t0:tb - t0 + _R, n0:n0 + Nc], src=o_sb,
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
        if _NOCC:
            nisa.dma_copy(dst=dst[0:tc, n0:n0 + Nc], src=src[0:tc, n0:n0 + Nc], dge_mode=nisa.dge_mode.swdge)
        else:
            ncc.all_reduce(dsts=[dst], srcs=[src], op=nl.add, replica_group=rg)
        nisa.dma_copy(dst=out[t0:t0 + tc, n0:n0 + Nc], src=dst[0:tc, n0:n0 + Nc],
                      dge_mode=nisa.dge_mode.swdge)
    return out


_wrapped = wrap_nki(_proj_ar_kernel)


def proj_all_reduce(x: torch.Tensor, w: torch.Tensor, ranks: tuple, lnc: int = 2,
                    chunk: int = None) -> torch.Tensor:
    """all_reduce(x @ w) over ``ranks``; x [T, K], w [K, N] bf16 (see fits())."""
    return _wrapped[lnc](x=x.contiguous(), w=w, replica_groups=tuple(ranks), chunk=chunk or CHUNK)


def rs_fits(T: int, K: int, N: int, world: int, n_cores: int = 2) -> bool:
    """Shapes proj_reduce_scatter takes (see fits()), and token chunks that split evenly over
    the ranks: T a multiple of 128 and of world, chunk / world dividing 128."""
    c = min(CHUNK, T)
    cs = c // world
    return fits(T, K, N, n_cores) and T % world == 0 and c % world == 0 and cs > 0 and _R % cs == 0 and T % c == 0


@nki.jit
def _proj_rs_kernel(x, w, replica_groups: tuple, chunk: int):
    """out [T / W, N] = reduce_scatter(x [T, K] @ w [K, N]) over the W ranks of ``replica_groups``
    (rank r gets rows r T / W..), bf16; the reduce-scatter in token chunks.

    Chunk i holds rows i cs.. (cs = chunk / W) of every rank's slice, rank-major: rank r's rows
    r T / W + i cs + j at chunk row r cs + j. Its reduce-scatter gives each rank rows i cs.. of
    its slice. A 128-row block of a chunk covers 128 / cs ranks.
    """
    c = nl.program_id(0)
    n_cores = nl.num_programs(0)
    T, K = x.shape
    _, N = w.shape
    W = len(replica_groups)
    Ts = T // W
    cs = chunk // W
    Nc = N // n_cores
    n0 = c * Nc
    KT = (K + _R - 1) // _R
    rg = ReplicaGroup([list(replica_groups)])
    f32 = nl.float32
    buf = nl.private_hbm if n_cores == 1 else nl.shared_hbm
    out = nl.ndarray((Ts, N), dtype=x.dtype, buffer=nl.shared_hbm)

    # resident weight columns, in PSUM-bank order (the first block's first bank needs only its
    # columns of every K tile)
    w_sb = nl.ndarray((_R, KT, Nc), dtype=w.dtype, buffer=nl.sbuf)
    for b0 in range(0, Nc, _BANK):
        bw = min(_BANK, Nc - b0)
        for kt in range(KT):
            kp = min(_R, K - kt * _R)
            nisa.dma_copy(dst=w_sb[0:kp, kt, b0:b0 + bw], src=w[kt * _R:kt * _R + kp, n0 + b0:n0 + b0 + bw],
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)

    rpb = _R // cs  # ranks per 128-row block
    for ci in range(T // chunk):
        src = nl.ndarray((chunk, N), dtype=x.dtype, buffer=buf, name=f"prs_src{ci}")
        dst = nl.ndarray((cs, N), dtype=x.dtype, buffer=buf, name=f"prs_dst{ci}")
        for blk in range(chunk // _R):
            x_sb = nl.ndarray((_R, K), dtype=x.dtype, buffer=nl.sbuf)
            for q in range(rpb):
                r = blk * rpb + q
                row = r * Ts + ci * cs
                nisa.dma_copy(dst=x_sb[q * cs:(q + 1) * cs, 0:K], src=x[row:row + cs, 0:K],
                              dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
            xT = nl.ndarray((_R, KT, _R), dtype=x.dtype, buffer=nl.sbuf)
            for kt in range(KT):
                kp = min(_R, K - kt * _R)
                tp = nl.ndarray((_R, _R), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp[0:kp, 0:_R], data=x_sb[0:_R, kt * _R:kt * _R + kp])
                nisa.tensor_copy(dst=xT[0:kp, kt, 0:_R], src=tp[0:kp, 0:_R])
            o_sb = nl.ndarray((_R, Nc), dtype=x.dtype, buffer=nl.sbuf)
            for b0 in range(0, Nc, _BANK):
                bw = min(_BANK, Nc - b0)
                ps = nl.ndarray((_R, _BANK), dtype=f32, buffer=nl.psum)
                for kt in range(KT):
                    kp = min(_R, K - kt * _R)
                    nisa.nc_matmul(dst=ps[0:_R, 0:bw], stationary=xT[0:kp, kt, 0:_R],
                                   moving=w_sb[0:kp, kt, b0:b0 + bw], accumulate=(kt > 0))
                nisa.tensor_copy(dst=o_sb[0:_R, b0:b0 + bw], src=ps[0:_R, 0:bw])
            nisa.dma_copy(dst=src[blk * _R:(blk + 1) * _R, n0:n0 + Nc], src=o_sb,
                          dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)
        if _NOCC:
            # timing only: this rank's rows of the chunk (no sum over the ranks)
            nisa.dma_copy(dst=dst[0:cs, n0:n0 + Nc], src=src[0:cs, n0:n0 + Nc], dge_mode=nisa.dge_mode.swdge)
        else:
            ncc.reduce_scatter(dsts=[dst], srcs=[src], replica_group=rg, collective_dim=0, op=nl.add)
        nisa.dma_copy(dst=out[ci * cs:(ci + 1) * cs, n0:n0 + Nc], src=dst[0:cs, n0:n0 + Nc],
                      dge_mode=nisa.dge_mode.swdge)
    return out


_wrapped_rs = wrap_nki(_proj_rs_kernel)


def proj_reduce_scatter(x: torch.Tensor, w: torch.Tensor, ranks: tuple, lnc: int = 2,
                        chunk: int = None) -> torch.Tensor:
    """reduce_scatter(x @ w, dim 0) over ``ranks`` (rank r gets rows r T / W..); see rs_fits()."""
    return _wrapped_rs[lnc](x=x.contiguous(), w=w, replica_groups=tuple(ranks), chunk=min(chunk or CHUNK, x.shape[0]))
