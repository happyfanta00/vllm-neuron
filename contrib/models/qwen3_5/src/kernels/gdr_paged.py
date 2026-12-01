# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Vendored from the Qwen3.8 fork of vllm-neuron (dev-1-qwen3-8-27b-tkg-gk,
vllm_neuron/_kernels/qwen3_8/nkilib/models/qwen3_8/gdn_delta_rule.py, nki-library commit
63efb1d4), adapted to the Qwen3.5 port's state pool:

  - the recurrent state lives in the two float32 page halves ``state_a``, ``state_b``
    ([P, rows, 128]) of kernels/deltanet_decode.py; a request's state DMA is one DMA per
    ``runs`` entry (kernels.deltanet_decode._head_runs: half, heads, key rows, page row),
    instead of one DMA into a single carrier at ``rec_offset``;
  - only the key-major path is kept usable (the pool holds S[k, :] in row k);
  - the state DMAs go to the scalar engine's queue, the sync queue is the weight stream of
    kernels/dn_layer.py.

The original docstring follows.

Gated delta rule for one decode token, batched over every (request, value head) slot.

Each slot s = b * Hv + h owns a recurrent state S_s [K, V]. The paged cache stores it as
value-major rows (page row v holds S_s[:, v]), so with V on partitions a slot is a [V, K]
tile T_s = S_s^T in exactly the cache layout, and the update needs no transpose:

    T_s  = T_s * exp(g_s)                       decay
    vh_s = sum_k T_s[:, k] * k_s[k]             what the memory returns for key k_s  [V]
    d_s  = beta_s * (v_s - vh_s)                the error, scaled                     [V]
    T_s += d_s (x) k_s                          write: T_s[v, k] += d_s[v] * k_s[k]
    o_s  = sum_k T_s[:, k] * q_s[k]             read from the updated memory          [V]

Every step is an element-wise op or a free-axis reduction on 128 partitions, so no step needs
a small matmul per slot. Each sum over k is one fused multiply-reduce instruction per slot,
and the Scalar Engine applies the decay, so the Vector Engine makes three passes over the
state in place of seven. k_s and
q_s are needed on every partition: they are broadcast with one-hot matmuls (exact in fp32,
one non-zero term each), as are the per-slot gates. Value head h reads key head
h // (Hv / Hk), so the key-head broadcasts are reused through a stride-0 view.

Key-major pages (key_major=True): page row k holds S_s[k, :]. K == V, so the page has the
same shape and the same DMA loads the [K, V] tile S_s with K on partitions. The PE sums over
partitions, so it does the two sums over k. The output then reads the state before the
update:

    o_s = (exp(g) * S_s + k_s (x) d_s)^T q_s = exp(g) * (S_s^T q_s) + (k_s . q_s) * d_s

    PE:     [u_s, w_s] = S_s^T [k_s, q_s]              one matmul, S_s is the stationary
    Vector: d_s = beta * (v_s - exp(g) * u_s),  o_s = exp(g) * w_s + (k_s . q_s) * d_s
            ([V, slots] columns, one instruction for each chunk)
    PE:     D_s[m, :] = d_s on every partition m     one one-hot matmul for all heads of a request
    Scalar: S_s = exp(g) * S_s
    Vector: S_s += k_s[m] * D_s[m, :]                one STT for each slot, no reduction

The Vector Engine makes one pass over the state in place of three.

With sums_bf16, the PE reads the fp32 state of the sums as bf16: the high 16 bits of each
fp32 word are bf16(S) rounded toward zero, so a bf16 view of the state tile gives them with
no copy. The PE loads a bf16 stationary much faster than an fp32 one. The update and the
pages stay fp32, so the rounding does not add up over the decode steps. The sums take a
factor 1 + 2^-9, which removes most of the bias of the round toward zero.

Head-interleaved pages (interleaved=True, with key_major): the page holds [K, Hv, V], so row k
of all Hv heads is one run of Hv * V fp32. Each partition then moves 3 KB in one DMA element
for a request (Hv = 6), in place of Hv elements of 512 B. The state DMAs set the speed of the
pipelined chunk loop at large batch, and the small elements slow them down.
"""

import nki.isa as nisa
import nki.language as nl

MM_FREE_MAX = 512  # free size of one matmul (mx_layout.MM_FREE_MAX)
P_MAX = 128


def kernel_assert(cond, msg):
    assert cond, msg

_CHUNK_SLOTS = 48  # slots per pass; bounds the SBUF of the state, broadcast and product tiles
# From this batch on, two state tiles let the next chunk load while the current one updates. With
# one tile, each chunk's load waits for the update of the chunk before it (c256: the delta rule
# waits a median 6.9 us for the state of each chunk). One chunk holds 8 requests, so every batch
# of 2 or more chunks gets two tiles.
_PIPELINE_MIN_BATCH = 9
# The layer loads the state before the conv (early_state) at batch 1, and from _EARLY_STATE_MIN_BATCH
# to _EARLY_STATE_MAX_BATCH: the whole state up to 8 requests (one state tile), else the first chunk.
# All state DMAs of a layer address one HBM carrier, so a later load waits for the conv write, and
# the conv write waits for in_proj and the conv. At batch 4 in the TP16 fold, the delta rule then
# waits about 7.5 us for the state. Isolated decode 8192/256 and 8192/1024, TPOT against #6711:
# batch 4 -1.0%, 8 -3.0%, 16 -2.0%. At batch 2 the layer is limited by the weight DMAs, so the
# early load only moves the next weights into the all-reduce (+3.3%). From batch 32, the early first
# chunk adds 3 MB to the all-reduce window of the MLP before it (+1.7% at 32, +6.5% at 64).
_EARLY_STATE_MIN_BATCH = 4
_EARLY_STATE_MAX_BATCH = 31
# From this batch on, the caller can run the state update during the all-reduce (deferred). A
# smaller batch is limited by the weight DMAs: o is ready earlier, but the all-reduce then shares
# the DMA engines with the next weights and takes longer (+5.7% at c16 in the TP16 fold).
_DEFER_MIN_BATCH = 4
# From this batch on, the deferred state writes run with the update, during the all-reduce. The
# writes then do not reach the MLP all-reduce (c128 in the TP16 fold: MLP all-reduce 20.6 us,
# against 29.0 us with the writes after the all-reduce). A smaller batch issues them after the
# all-reduce, which they slow less there (c64: GDN all-reduce 22.2 us, against 26.1 us).
_DEFER_WRITES_IN_AR_MIN_BATCH = 8
_PSUM_FP32_COLS = 512
# The mean relative loss of a round toward zero to bf16 is about 2^-9.
_TRUNC_BF16_GAIN = 1.0 + 2.0**-9
# The largest batch whose selectors the decode stack builds one time for all GDN layers.
# sel takes B * B * 512 bytes on each partition: 32 KiB at this batch.
SELECTORS_MAX_BATCH = 64


def one_hot_selectors(B: int):
    """ident [B, B] and sel [B, B, 128] fp32: ident[p, b] = sel[p, b, m] = (p == b).

    The selectors depend only on B, and the iota that builds them runs on GpSimd for
    B * 128 elements on each partition. The decode stack builds them one time and gives
    them to each GDN layer.
    """
    ident_i = nl.ndarray((B, B), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=ident_i, pattern=[[-1, B]], offset=0, channel_multiplier=1)
    ident = nl.ndarray((B, B), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=ident, data=ident_i, op0=nl.equal, operand0=0.0)
    sel_i = nl.ndarray((B, B, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=sel_i, pattern=[[-1, B], [0, P_MAX]], offset=0, channel_multiplier=1)
    sel = nl.ndarray((B, B, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=sel, data=sel_i, op0=nl.equal, operand0=0.0)
    return ident, sel


def _broadcast_rows(dst, sel, b: int, src):
    """dst [128, N] = row b of src [B, N], on every partition (one-hot matmul, exact).

    The Scalar Engine copies the result out of PSUM, so the Vector Engine stays free for the
    delta rule.
    """
    N = src.shape[1]
    for c0 in range(0, N, _PSUM_FP32_COLS):
        cw = min(_PSUM_FP32_COLS, N - c0)
        ps = nl.ndarray((P_MAX, cw), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps, sel[:, b, :], src[:, c0 : c0 + cw], is_stationary_onezero=True)
        nisa.activation(dst=dst[:, c0 : c0 + cw], data=ps, op=nl.copy)


def _broadcast_slots(dst, ident, src, B: int):
    """dst [128, B * N] with dst[:, b * N + n] = src[b, n] on every partition, for src [B, N] fp32."""
    N = src.shape[1]
    # masked[p, b, n] = src[p, n] * (p == b): summing over partitions picks row b.
    masked = nl.ndarray((B, B, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(
        dst=masked,
        data1=src.expand_dim(1).broadcast(1, B),
        data2=ident.expand_dim(2).broadcast(2, N),
        op=nl.multiply,
    )
    flat = masked.reshape((B, B * N))
    ones = nl.ndarray((B, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    for c0 in range(0, B * N, _PSUM_FP32_COLS):
        cw = min(_PSUM_FP32_COLS, B * N - c0)
        ps = nl.ndarray((P_MAX, cw), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(ps, ones, flat[:, c0 : c0 + cw], is_stationary_onezero=True)
        nisa.activation(dst=dst[:, c0 : c0 + cw], data=ps, op=nl.copy)


def _value_columns(dst, v_rows, B: int, Hv: int, V: int):
    """dst [V, B * Hv] with dst[:, b * Hv + h] = v_rows[b, h * V : (h + 1) * V] (PE transposes)."""
    group = max(1, _PSUM_FP32_COLS // B)
    dst3 = dst.reshape((V, B, Hv))
    for h0 in range(0, Hv, group):
        ng = min(group, Hv - h0)
        ps = nl.ndarray((V, ng, B), dtype=v_rows.dtype, buffer=nl.psum)
        for j in range(ng):
            h = h0 + j
            nisa.nc_transpose(dst=ps[:, j, :], data=v_rows[:, h * V : (h + 1) * V], engine=nisa.tensor_engine)
        nisa.tensor_copy(dst=dst3[:, :, h0 : h0 + ng], src=ps.permute((0, 2, 1)))


def _key_columns(dst, rows, Hk: int, K: int):
    """dst[:, b, kh] = rows[b, kh * K : (kh + 1) * K], for dst a [K, B, Hk] view (PE transposes)."""
    B = rows.shape[0]
    for kh in range(Hk):
        ps = nl.ndarray((K, B), dtype=rows.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=ps, data=rows[:, kh * K : (kh + 1) * K], engine=nisa.tensor_engine)
        nisa.tensor_copy(dst=dst[:, :, kh], src=ps)


def _page_row(state_pages, num_pages: int, pg_raw=None):
    """The [1, 2 B] page row of the state DMAs. An out-of-range page becomes the null page 0
    (pg * (pg < P) is exact in int32). pg_raw is the int32 row of state_pages, or None."""
    B = state_pages.shape[0]
    if pg_raw is None:
        # The page row of the state DMAs has its own one-partition load, so the first state DMA does
        # not wait for the 128-partition broadcast.
        pg_raw = nl.ndarray((1, 2 * B), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pg_raw, src=state_pages.ap(pattern=[[2 * B, 1], [1, 2 * B]], offset=0))
    pg_ok = nl.ndarray((1, 2 * B), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pg_ok, data=pg_raw, op0=nl.less, operand0=num_pages)
    pg_row = nl.ndarray((1, 2 * B), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pg_row, data1=pg_raw, data2=pg_ok, op=nl.multiply)
    return pg_row


def _page_pattern(Hv: int, K: int, V: int, interleaved: bool) -> list:
    """The page pattern of one request: partition p, then slot h of the request, then 128 fp32.
    Interleaved pages hold the Hv rows of partition p as one run, so one 2D element covers them."""
    return [[Hv * K, V], [1, Hv * K]] if interleaved else [[K, V], [V * K, Hv], [1, K]]


def _request_slots(T, j: int, Hv: int, K: int, interleaved: bool):
    """The Hv slots of request j in T, in the shape of _page_pattern."""
    if interleaved:
        return T.reshape((T.shape[0], T.shape[1] * K))[:, j * Hv * K : (j + 1) * Hv * K]
    return T[:, j * Hv : (j + 1) * Hv, :]


def _first_chunk(B: int, Hv: int) -> int:
    """Requests in the first chunk of gated_delta_rule_paged."""
    return max(1, min(B, _CHUNK_SLOTS // Hv))


def early_state_fits(B: int, Hv: int) -> bool:
    """True when the layer loads the state with early_state(): at batch 1, and from
    _EARLY_STATE_MIN_BATCH to _EARLY_STATE_MAX_BATCH. With one chunk the early tile holds the whole
    state; with two or more it is the first of the two state tiles (needs _PIPELINE_MIN_BATCH)."""
    if not (B == 1 or _EARLY_STATE_MIN_BATCH <= B <= _EARLY_STATE_MAX_BATCH):
        return False
    return B <= _first_chunk(B, Hv) or B >= _PIPELINE_MIN_BATCH


def early_state(state_a, state_b, runs, state_pages, Hv: int, K: int, interleaved: bool = False, pg_raw=None):
    """Load the recurrent state of the first chunk for the ``early`` argument of gated_delta_rule_paged.

    All state DMAs of a layer address one HBM carrier, so a state load waits for each carrier write
    before it in program order. Call this before the conv state write, so the load does not wait
    for the conv. Needs early_state_fits(B, Hv). With one chunk the tile holds all B requests; with
    a pipelined batch it is the first of the two state tiles. pg_raw is the [1, 2 B] int32 row of
    state_pages, or None to load it here.
    """
    B = state_pages.shape[0]
    V = P_MAX
    kernel_assert(early_state_fits(B, Hv), f"early_state needs one chunk or two state tiles, got {B=}, {Hv=}")
    kernel_assert(not interleaved, "the pool pages are not head-interleaved")
    pg_row = _page_row(state_pages, state_a.shape[0], pg_raw)
    R = _first_chunk(B, Hv)
    T = nl.ndarray((V, R * Hv, K), dtype=nl.float32, buffer=nl.sbuf)
    regs = [nisa.scalar_load(pg_row[0:1, 2 * j : 2 * j + 1]) for j in range(R)]
    for j in range(R):
        _run_dmas(T, j, Hv, K, state_a, state_b, runs, regs[j], load=True)
    return dict(pg_row=pg_row, T=T)


# Queue of the state DMAs (the caller may set it before tracing; see the module docstring). A list
# of queues spreads the requests over them (request j uses STATE_DMA[j % len]).
STATE_DMA = dict(dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar)


def _run_dmas(T, j, Hv, K, state_a, state_b, runs, reg, load: bool):
    """Load (or write) the Hv state slots of request j of T from (to) its page, one DMA per run.

    A run (half, j0, j1, k0, k1, row0) covers local heads j0..j1-1, key rows k0..k1-1 of each,
    starting at page-half row row0. The page comes from the register ``reg``.
    """
    q = STATE_DMA[j % len(STATE_DMA)] if isinstance(STATE_DMA, list) else STATE_DMA
    for half, j0, j1, k0, k1, row0 in runs:
        src_t = state_a if half == 0 else state_b
        P, rows, R_ = src_t.shape
        flat = src_t.reshape((P, rows * R_))
        hbm = flat.ap(pattern=[[R_, k1 - k0], [R_ * R_, j1 - j0], [1, K]], offset=row0 * R_,
                      scalar_offset=reg, indirect_dim=0)
        sb = T[k0:k1, j * Hv + j0 : j * Hv + j1, :]
        if load:
            nisa.dma_copy(dst=sb, src=hbm, **q)
        else:
            nisa.dma_copy(dst=hbm, src=sb, **q)


def gated_delta_rule_paged(
    o_cols,
    qn,
    kn,
    v_rows,
    beta,
    exp_g,
    state_a,
    state_b,
    runs,
    state_pages,
    num_k_heads: int,
    selectors=None,
    key_major: bool = False,
    sums_bf16: bool = False,
    interleaved: bool = False,
    early: dict = None,
    deferred: list = None,
):
    """Run the gated delta rule for every (request, value head) slot on the paged recurrent state.

    Args:
        o_cols: [V, Hv * B] SBUF fp32 output, column h * B + b holds o for request b, value head h.
        qn: [B, Hk * K] SBUF fp32, L2-normalized q, already scaled by 1 / sqrt(K).
        kn: [B, Hk * K] SBUF fp32, L2-normalized k.
        v_rows: [B, Hv * V] SBUF fp32 view, the conv output's v columns.
        beta: [B, Hv] SBUF fp32, sigmoid(b).
        exp_g: [B, Hv] SBUF fp32, the decay exp(g).
        state: [P, page] @ HBM bf16 carrier; its fp32 view holds the recurrent page [Hv, V, K] of
            each page at fp32 element ``rec_offset``. Updated in place.
        rec_offset: fp32 element offset of the recurrent state in a page.
        state_pages: [B, 2] @ HBM int32, read page and write page. An out-of-range read starts
            from a zero state. An out-of-range write goes to the null page 0: the page DMAs
            need an in-range page, because they do not skip an out-of-range one on hardware.
        num_k_heads: Hk.
        selectors: (ident, sel) of one_hot_selectors(B), or None to build them here.
        key_major: True when a page holds S[k, :] in row k (needs K == V). False when it
            holds S[:, v] in row v, the layout of the serving cache.
        sums_bf16: With key_major, the PE reads the state of the [u, w] sums through its bf16
            high-half view, with bf16 k and q (module docstring). The state stays fp32.
        interleaved: With key_major, a page holds [K, Hv, V]: row k of all heads is contiguous.
        early: early_state() of this layer, or None. It holds the page rows and the loaded state.
        deferred: A list, or None. With a list, a key-major call of one chunk and at least
            _DEFER_MIN_BATCH requests computes o only.
            It appends a pair of callables: the state update, and the state writes. The caller
            calls the update after it issues the all-reduce of out_proj, and the writes after
            the all-reduce. From _DEFER_WRITES_IN_AR_MIN_BATCH requests, the update also
            issues the writes, and the second callable does nothing.
    """
    B = qn.shape[0]
    Hv = beta.shape[1]
    V = v_rows.shape[1] // Hv
    K = qn.shape[1] // num_k_heads
    Hk = num_k_heads
    gqa = Hv // Hk
    kernel_assert(V == P_MAX, f"the batched delta rule needs V == {P_MAX}, got {V=}")
    kernel_assert(Hk * K <= MM_FREE_MAX * 4, f"Hk * K too large: {Hk * K}")
    kernel_assert(not key_major or K == V, f"key-major pages need K == V, got {K=}, {V=}")
    kernel_assert(not interleaved or key_major, "head-interleaved pages need key_major")
    sums_bf16 = sums_bf16 and key_major

    # One DMA per request and direction: page p starts at fp32 element p * page + rec_offset.
    # An out-of-range page becomes the null page 0 (pg * (pg < P) is exact in int32).
    kernel_assert(key_major and not interleaved, "the pool holds key-major, not interleaved, pages")
    num_pages = state_a.shape[0]
    # The [B, 2] page table on all V partitions, in its HBM order (read page 2b, write page 2b + 1).
    # One contiguous row of 8 * B bytes per partition. A strided load moves 4 bytes per DMA
    # element, and at B = 64 its 128 rows hold all 16 DMA queues for about 90 us.
    pg_all = nl.ndarray((V, 2 * B), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pg_all, src=state_pages.ap(pattern=[[0, V], [1, 2 * B]], offset=0))
    pg_row = _page_row(state_pages, num_pages) if early is None else early["pg_row"]

    R_max = _first_chunk(B, Hv)
    chunks = [(b0, min(R_max, B - b0)) for b0 in range(0, B, R_max)]

    # The page pattern of one request: partition p, then slot h of the request, then 128 fp32.
    # Interleaved pages hold the Hv rows of partition p as one run, so one 2D element covers them.
    page_pattern = _page_pattern(Hv, K, V, interleaved)

    def _slots(T, j):
        return _request_slots(T, j, Hv, K, interleaved)

    def _page_regs(b0, R, col):
        """Registers with the page of requests b0 .. b0 + R - 1: col 0 = read page, 1 = write page.

        All state DMAs address one HBM tensor at dynamic offsets, so each state DMA waits for
        the previous one. A DMA with an SBUF scalar_offset loads its page into a register after
        that wait (about 0.6 us of Sync per DMA). These registers load before the chunk, so the
        serialized DMAs do not include the load.
        """
        return [nisa.scalar_load(pg_row[0:1, 2 * (b0 + j) + col : 2 * (b0 + j) + col + 1]) for j in range(R)]

    def _load_state(T, b0, R, regs):
        """T[k, j * Hv + h, v] = S[k, v] of request b0 + j, value head h (key-major pages)."""
        for j in range(R):
            _run_dmas(T, j, Hv, K, state_a, state_b, runs, regs[j], load=True)

    def _write_state(T, b0, j, reg):
        """Write the Hv state slots of request b0 + j to its write page (reg: _page_regs)."""
        _run_dmas(T, j, Hv, K, state_a, state_b, runs, reg, load=False)

    # From _PIPELINE_MIN_BATCH on: two state tiles, so the next chunk loads into one while the
    # current chunk updates the other. A load writes every slot that the chunk reads (an invalid
    # page reads the null page), so these tiles need no memset.
    pipelined = B >= _PIPELINE_MIN_BATCH
    if pipelined:
        n_tiles = min(2, len(chunks))
        if early is not None:
            # The first chunk is in the early tile already (loaded before the conv write).
            Ts = [early["T"]] + [nl.ndarray((V, R_max * Hv, K), dtype=nl.float32, buffer=nl.sbuf) for _ in range(n_tiles - 1)]
        else:
            Ts = [nl.ndarray((V, R_max * Hv, K), dtype=nl.float32, buffer=nl.sbuf) for _ in range(n_tiles)]
            # The first load needs only the page row, so it starts before the gates and broadcasts.
            _load_state(Ts[0], *chunks[0], _page_regs(*chunks[0], 0))

    # 1 for a request that reads its page, 0 for a cold or invalid one, on all V partitions.
    rd_ok = nl.ndarray((V, B), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=rd_ok, data=pg_all.ap(pattern=[[2 * B, V], [2, B]], offset=0), op0=nl.less, operand0=float(num_pages)
    )

    ident, sel = one_hot_selectors(B) if selectors is None else selectors
    # Per-slot decay and beta, and the value columns, on all V partitions (slot s = b * Hv + h).
    alpha_b = nl.ndarray((V, B * Hv), dtype=nl.float32, buffer=nl.sbuf)
    beta_b = nl.ndarray((V, B * Hv), dtype=nl.float32, buffer=nl.sbuf)
    _broadcast_slots(alpha_b, ident, exp_g, B)
    # The decay also clears the state that a cold or invalid request read from the null page.
    alpha3 = alpha_b.reshape((V, B, Hv))
    nisa.tensor_tensor(dst=alpha3, data1=alpha3, data2=rd_ok.expand_dim(2).broadcast(2, Hv), op=nl.multiply)
    _broadcast_slots(beta_b, ident, beta, B)
    # A padding request (no valid read or write page) writes its state to the null page, where the
    # cold requests start. beta = 0 keeps its state at 0 (its decay is 0 already), so the null
    # page stays zero.
    keep = nl.ndarray((V, B), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=keep, data=pg_all.ap(pattern=[[2 * B, V], [2, B]], offset=1), op0=nl.less, operand0=float(num_pages)
    )
    nisa.tensor_tensor(dst=keep, data1=keep, data2=rd_ok, op=nl.maximum)
    beta3 = beta_b.reshape((V, B, Hv))
    nisa.tensor_tensor(dst=beta3, data1=beta3, data2=keep.expand_dim(2).broadcast(2, Hv), op=nl.multiply)
    v_cols = nl.ndarray((V, B * Hv), dtype=nl.float32, buffer=nl.sbuf)
    _value_columns(v_cols, v_rows, B, Hv, V)
    o_cols3 = o_cols.reshape((V, Hv, B))

    if key_major:
        # The PE moving operand of each (request, key head): [k, q] as two columns, K on partitions.
        kq_cols = nl.ndarray((K, B, Hk, 2), dtype=nl.float32, buffer=nl.sbuf)
        _key_columns(kq_cols[:, :, :, 0], kn, Hk, K)
        _key_columns(kq_cols[:, :, :, 1], qn, Hk, K)
        kq_mov = kq_cols
        alpha_uw = alpha_b
        if sums_bf16:
            # The bf16 moving operand of the high-half sums, and the decay of the sums with
            # the gain that removes the bias of the round toward zero.
            kq_mov = nl.ndarray((K, B, Hk, 2), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kq_mov, src=kq_cols)
            alpha_uw = nl.ndarray((V, B * Hv), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=alpha_uw, data=alpha_b, op0=nl.multiply, operand0=_TRUNC_BF16_GAIN)
        # k . q of each slot on all V partitions, in the slot order of alpha_b.
        kq_dot = nl.ndarray((B, Hk), dtype=nl.float32, buffer=nl.sbuf)
        kq_junk = nl.ndarray((B, K), dtype=nl.float32, buffer=nl.sbuf)
        for kh in range(Hk):
            nisa.scalar_tensor_tensor(
                dst=kq_junk,
                data=kn[:, kh * K : (kh + 1) * K],
                op0=nl.multiply,
                operand0=1.0,
                op1=nl.multiply,
                operand1=qn[:, kh * K : (kh + 1) * K],
                reduce_op=nl.add,
                reduce_res=kq_dot[:, kh : kh + 1],
            )
        kq_hv = nl.ndarray((B, Hv), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=kq_hv.reshape((B, Hk, gqa)), src=kq_dot.expand_dim(2).broadcast(2, gqa))
        kq_b = nl.ndarray((V, B * Hv), dtype=nl.float32, buffer=nl.sbuf)
        _broadcast_slots(kq_b, ident, kq_hv, B)
        # d of every (head, request) as columns, and as rows on the request partitions. The
        # transposes read all B columns, and the D matmuls read all B rows, so both start at 0.
        d_cols = nl.ndarray((V, Hv, B), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=d_cols, value=0.0)
        # Two row buffers: the two halves of a chunk use different ones, so the transposes of
        # the second half do not wait for the D matmuls of the first half.
        d_rows2 = [nl.ndarray((B, Hv, V), dtype=nl.float32, buffer=nl.sbuf) for _ in range(2)]
        for buf in d_rows2:
            nisa.memset(dst=buf, value=0.0)

    for ci, (b0, R) in enumerate(chunks):
        n_c = R * Hv
        s0 = b0 * Hv
        a_n = R * Hk
        # The write pages of this chunk, and the read pages of the next chunk.
        wr_regs = _page_regs(b0, R, 1)
        if pipelined:
            T = Ts[ci % 2]
            if ci + 1 < len(chunks):
                _load_state(Ts[(ci + 1) % 2], *chunks[ci + 1], _page_regs(*chunks[ci + 1], 0))
        else:
            # ---- state of the chunk's slots in the page layout: T[v, s, k] = S_s[k, v], or
            # T[k, s, v] = S_s[k, v] for key-major pages ----
            # With early, the state of the only chunk is loaded already. The early tile has no
            # memset: a load writes every slot that the chunk reads (an invalid page reads the
            # null page).
            if early is not None:
                kernel_assert(len(chunks) == 1, "early holds the state of one chunk")
                T = early["T"]
            else:
                T = nl.ndarray((V, n_c, K), dtype=nl.float32, buffer=nl.sbuf)
                nisa.memset(dst=T, value=0.0)
                _load_state(T, b0, R, _page_regs(b0, R, 0))

        if key_major:
            alpha = alpha_b[:, s0 : s0 + n_c]
            alpha_s = alpha_uw[:, s0 : s0 + n_c]
            uw = nl.ndarray((V, n_c, 2), dtype=nl.float32, buffer=nl.psum)
            # The stationary of slot j: the fp32 state, or the high half of each fp32 word
            # (element 1 of each bf16 pair on a little-endian core).
            if sums_bf16:
                T_hi = T.view(nl.bfloat16).reshape((T.shape[0], T.shape[1], K, 2))

            def _sums(j0, j1):
                """uw[:, j] = S_j^T [k, q] for slots j0..j1, from the state before the decay."""
                for j in range(j0, j1):
                    stat = T_hi[:, j, :, 1] if sums_bf16 else T[:, j, :]
                    nisa.nc_matmul(
                        uw[:, j, :], stat, kq_mov[:, b0 + j // Hv, (j % Hv) // gqa, :], accumulate=False
                    )

            def _d_and_o(r0, r1):
                """d = beta * (v - exp(g) * u) and o = exp(g) * w + (k . q) * d for requests r0..r1."""
                j0, j1 = r0 * Hv, r1 * Hv
                n = j1 - j0
                t = nl.ndarray((V, n), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=t, data1=uw[:, j0:j1, 0], data2=alpha_s[:, j0:j1], op=nl.multiply)
                nisa.tensor_tensor(dst=t, data1=v_cols[:, s0 + j0 : s0 + j1], data2=t, op=nl.subtract)
                d = nl.ndarray((V, n), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=d, data1=t, data2=beta_b[:, s0 + j0 : s0 + j1], op=nl.multiply)
                o2 = nl.ndarray((V, n), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=o2, data1=uw[:, j0:j1, 1], data2=alpha_s[:, j0:j1], op=nl.multiply)
                nisa.tensor_tensor(dst=t, data1=d, data2=kq_b[:, s0 + j0 : s0 + j1], op=nl.multiply)
                nisa.tensor_tensor(dst=o2, data1=o2, data2=t, op=nl.add)
                rn = r1 - r0
                nisa.tensor_copy(
                    dst=o_cols3[:, :, b0 + r0 : b0 + r1], src=o2.reshape((V, rn, Hv)).permute((0, 2, 1))
                )
                nisa.tensor_copy(
                    dst=d_cols[:, :, b0 + r0 : b0 + r1], src=d.reshape((V, rn, Hv)).permute((0, 2, 1))
                )

            def _d_rows(buf):
                """buf[b, h, :] = d of (request b, head h): one PE transpose for each head."""
                for h in range(Hv):
                    tp = nl.ndarray((B, V), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_transpose(dst=tp, data=d_cols[:, h, :], engine=nisa.tensor_engine)
                    nisa.tensor_copy(dst=buf[:, h, :], src=tp)

            def _update(r0, r1, buf, write=True):
                """S += k (x) d for requests r0..r1. One one-hot matmul puts the d of all Hv heads
                of a request on every partition (exact in fp32: one term). write=False leaves
                the state writes to the caller."""
                for r in range(r0, r1):
                    b = b0 + r
                    d_ps = nl.ndarray((K, Hv * V), dtype=nl.float32, buffer=nl.psum)
                    flat = buf.reshape((B, Hv * V))
                    for c0 in range(0, Hv * V, _PSUM_FP32_COLS):
                        cw = min(_PSUM_FP32_COLS, Hv * V - c0)
                        nisa.nc_matmul(
                            d_ps[:, c0 : c0 + cw],
                            sel[:, b, 0:K],
                            flat[:, c0 : c0 + cw],
                            is_stationary_onezero=True,
                            accumulate=False,
                        )
                    for h in range(Hv):
                        j = r * Hv + h
                        nisa.scalar_tensor_tensor(
                            dst=T[:, j, :],
                            data=d_ps[:, h * V : (h + 1) * V],
                            op0=nl.multiply,
                            operand0=kq_cols[:, b, h // gqa, 0:1],
                            op1=nl.add,
                            operand1=T[:, j, :],
                        )
                    # Write the request now, so the last write of the chunk does not wait for
                    # the other requests.
                    if write:
                        _write_state(T, b0, r, wr_regs[r])

            # Two halves of requests. The PE does the sums of the second half while the Vector
            # Engine does d and o of the first half, and the first transposes run between them.
            rA = (R + 1) // 2
            nA = rA * Hv
            jB = nA + (n_c - nA) // 2
            defer = deferred is not None and len(chunks) == 1 and B >= _DEFER_MIN_BATCH

            def _decay():
                # S = exp(g) * S on the Scalar Engine, after the sums read the state.
                for j in range(n_c):
                    nisa.activation(dst=T[:, j, :], data=T[:, j, :], op=nl.copy, scale=alpha[:, j : j + 1])

            _sums(0, nA)
            _sums(nA, jB)
            _d_and_o(0, rA)
            if defer:
                # o needs only the sums. The caller runs the state update after it issues the
                # all-reduce of out_proj, so the engines do the update during the all-reduce.
                _sums(jB, n_c)
                if rA < R:
                    _d_and_o(rA, R)

                writes_in_ar = B >= _DEFER_WRITES_IN_AR_MIN_BATCH

                def _finish(rA=rA, R=R, _decay=_decay):
                    _d_rows(d_rows2[0])
                    _decay()
                    if rA < R:
                        _d_rows(d_rows2[1])
                    _update(0, rA, d_rows2[0], write=writes_in_ar)
                    if rA < R:
                        _update(rA, R, d_rows2[1], write=writes_in_ar)

                def _writes(after, T=T, b0=b0, R=R, wr_regs=wr_regs):
                    if writes_in_ar:
                        return
                    # The state writes share the DMA engines with an all-reduce, so they start
                    # after it. after is an SBUF tile that the all-reduce result writes. One word
                    # of each request becomes word | (after & 0): the bits do not change, but the
                    # write of the request then waits for ``after``.
                    n_free = 1
                    for dim in after.shape[1:]:
                        n_free *= dim
                    flat = after.view(nl.int16).reshape((after.shape[0], n_free))[0:1, 0:1]
                    zero = nl.ndarray((1, 1), dtype=nl.int16, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=zero, data=flat, op0=nl.bitwise_and, operand0=0, engine=nisa.engine.vector)
                    T_i = T.view(nl.int16)
                    for r in range(R):
                        word = T_i[0:1, r * Hv, 0:1]
                        nisa.tensor_tensor(dst=word, data1=word, data2=zero, op=nl.bitwise_or, engine=nisa.engine.vector)
                        _write_state(T, b0, r, wr_regs[r])

                deferred.append((_finish, _writes))
            else:
                _d_rows(d_rows2[0])
                _sums(jB, n_c)
                _decay()
                if rA < R:
                    _d_and_o(rA, R)
                    _d_rows(d_rows2[1])
                _update(0, rA, d_rows2[0])
                if rA < R:
                    _update(rA, R, d_rows2[1])
        else:
            # ---- q and k of each request on every partition: [V, R * Hk * K] ----
            qb = nl.ndarray((V, R, Hk * K), dtype=nl.float32, buffer=nl.sbuf)
            kb = nl.ndarray((V, R, Hk * K), dtype=nl.float32, buffer=nl.sbuf)
            for j in range(R):
                _broadcast_rows(qb[:, j, :], sel, b0 + j, qn)
                _broadcast_rows(kb[:, j, :], sel, b0 + j, kn)

            # Slot j of the chunk reads the key head j // gqa of kb and qb.
            kb3 = kb.reshape((V, a_n, K))
            qb3 = qb.reshape((V, a_n, K))
            alpha = alpha_b[:, s0 : s0 + n_c]
            # Each sum over k is one fused multiply-reduce for each slot. The two wide passes of a
            # product and a reduction cost more Vector Engine time than these short instructions.
            junk = nl.ndarray((V, K), dtype=nl.float32, buffer=nl.sbuf)

            # vh = (T * exp(g)) . k, from the state before the decay
            vh = nl.ndarray((V, n_c), dtype=nl.float32, buffer=nl.sbuf)
            for j in range(n_c):
                nisa.scalar_tensor_tensor(
                    dst=junk,
                    data=T[:, j, :],
                    op0=nl.multiply,
                    operand0=alpha[:, j : j + 1],
                    op1=nl.multiply,
                    operand1=kb3[:, j // gqa, :],
                    reduce_op=nl.add,
                    reduce_res=vh[:, j : j + 1],
                )
            # d = beta * (v - vh)
            d = nl.ndarray((V, n_c), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=d, data1=v_cols[:, s0 : s0 + n_c], data2=vh, op=nl.subtract)
            nisa.tensor_tensor(dst=d, data1=d, data2=beta_b[:, s0 : s0 + n_c], op=nl.multiply)
            # T = T * exp(g) + d (x) k: the Scalar Engine decays a slot, then the Vector Engine
            # adds its rank-one update, so the two engines work on different slots at a time.
            for j in range(n_c):
                nisa.activation(dst=T[:, j, :], data=T[:, j, :], op=nl.copy, scale=alpha[:, j : j + 1])
                nisa.scalar_tensor_tensor(
                    dst=T[:, j, :],
                    data=kb3[:, j // gqa, :],
                    op0=nl.multiply,
                    operand0=d[:, j : j + 1],
                    op1=nl.add,
                    operand1=T[:, j, :],
                )
            # o = T . q, written as columns h * B + b
            o2 = nl.ndarray((V, n_c), dtype=nl.float32, buffer=nl.sbuf)
            for j in range(n_c):
                nisa.scalar_tensor_tensor(
                    dst=junk,
                    data=T[:, j, :],
                    op0=nl.multiply,
                    operand0=1.0,
                    op1=nl.multiply,
                    operand1=qb3[:, j // gqa, :],
                    reduce_op=nl.add,
                    reduce_res=o2[:, j : j + 1],
                )
            # o as columns h * B + b
            nisa.tensor_copy(dst=o_cols3[:, :, b0 : b0 + R], src=o2.reshape((V, R, Hv)).permute((0, 2, 1)))

        # ---- write the updated state back to the pages ----
        # The writes go on the Sync queue, as the reads do. On the Scalar queue, the Scalar
        # Engine issues them before the q and k broadcast copies of the next chunk, and the
        # Vector Engine then waits for these copies. The key-major path writes each request
        # after its update.
        if not key_major:
            for j in range(R):
                _write_state(T, b0, j, wr_regs[j])
