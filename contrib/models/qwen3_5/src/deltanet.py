# SPDX-License-Identifier: Apache-2.0
"""Gated DeltaNet mixer of Qwen3.5 (the ``linear_attention`` layers).

A DeltaNet layer keeps two fixed-size states per sequence instead of a KV
cache: the conv window ``[kernel - 1, conv_dim]`` (the pre-conv q/k/v of the
last ``kernel - 1`` tokens) and the delta-rule memory
``[value_heads, head_k_dim, head_v_dim]`` in float32. Model Runner V2 keeps
both in its recurrent state cache (``RecurrentLayerSpec``); this module reads
and writes them with ``vllm_neuron.functional.recurrent_state`` from the
per-layer recurrent metadata.

The math runs on the plugin's GDN kernels (``vllm_neuron.functional.
gated_delta_net``): ``gdn_conv1d``, ``gdn_prefill`` and ``gdn_decode``. Where a
kernel cannot run (CPU, or a shape it rejects), the same file's torch
references take over.

Weights are stored transposed (``[in_features, out_features]``) and
activations are ``[tokens, hidden]``, as elsewhere in the plugin.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.distributed.parallel_state import get_tp_group

from vllm_neuron.functional.gated_delta_net import (
    chunked_gated_delta_rule,
    gdn_conv1d,
    gdn_conv1d_reject_reason,
    gdn_decode,
    gdn_decode_reject_reason,
    gdn_prefill,
    gdn_prefill_reject_reason,
    recurrent_gated_delta_rule,
    repeat_gdn_key_heads,
)
from vllm_neuron.functional.recurrent_state import (
    prepare_mamba_state_cache_access,
    read_mamba_state_pages,
    write_mamba_state_pages,
)
from vllm_neuron.model.kv_cache import RECURRENT_STATE_CHECKPOINT_EACH_TOKEN
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .agent_flags import DN_DECODE_V6P, DN_QKVZ_FUSED
from .config import Qwen3_5TextConfig

def l2norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """``x / ||x||`` over the last dim (``gated_delta_net.l2norm``)."""
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


# Chunk length of the torch prefill reference.
_TORCH_CHUNK = 64


# ``in_proj_qkv`` and ``conv1d`` are single checkpoint tensors whose output dim
# is ``[q | k | v]``; each segment is sharded on its own and re-concatenated.


def _segment_shard_loader(
    segment_sizes: tuple[int, ...],
    num_shards: int,
    *,
    segment_shards: tuple[int, ...] | None = None,
    is_storage_transposed: bool,
    squeeze_dim: int | None = None,
) -> SafetensorsWeightLoader:
    """Shard each ``[q | k | v]`` segment of one tensor, then re-concatenate.

    Args:
        segment_sizes: Global size of each segment along the checkpoint's dim 0.
        num_shards: TP world size.
        segment_shards: How many distinct shards each segment is cut into.
            Defaults to ``num_shards`` for every segment. A segment given fewer
            shards than the world is *replicated*: ``num_shards // shards``
            consecutive ranks receive the same slice. That is what lets a
            segment whose head count is smaller than the world still be loaded
            -- see the replication note in ``Qwen3_5GatedDeltaNet.__init__``.
        is_storage_transposed: Transpose the result, for the plugin's
            ``[in_features, out_features]`` parameter layout.
        squeeze_dim: Drop this dim after slicing. ``conv1d.weight`` is
            ``[conv_dim, 1, kernel]`` and the singleton input-channel dim is
            not wanted.
    """
    if segment_shards is None:
        segment_shards = (num_shards,) * len(segment_sizes)

    def transform(slices: list, rank: int) -> torch.Tensor:
        assert len(slices) == 1, "_segment_shard_loader() takes a single tensor"
        slice_obj = slices[0]
        ndim = len(slice_obj.get_shape())

        parts = []
        offset = 0
        for size, shards in zip(segment_sizes, segment_shards):
            per_rank = size // shards
            replicas = num_shards // shards
            start = offset + ((rank % num_shards) // replicas) * per_rank
            sel = [slice(None)] * ndim
            sel[0] = slice(start, start + per_rank)
            parts.append(slice_obj[tuple(sel)])
            offset += size

        result = torch.cat(parts, dim=0)
        if squeeze_dim is not None:
            result = result.squeeze(squeeze_dim)
        if is_storage_transposed:
            result = result.T
        return result

    return SafetensorsWeightLoader(transform=transform)


def _stacked_shard_loader(
    num_shards: int,
    *,
    is_storage_transposed: bool,
) -> SafetensorsWeightLoader:
    """Shard several checkpoint tensors on dim 0 and concatenate them.

    Used to fuse ``in_proj_b`` and ``in_proj_a`` (both ``[num_v_heads, hidden]``)
    into one projection, and to fuse the per-head ``dt_bias``/``A_log`` vectors.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        parts = []
        for slice_obj in slices:
            size = slice_obj.get_shape()[0]
            per_rank = size // num_shards
            start = (rank % num_shards) * per_rank
            parts.append(slice_obj[start : start + per_rank])
        result = torch.cat(parts, dim=0)
        return result.T if is_storage_transposed else result

    return SafetensorsWeightLoader(transform=transform)


def _finite_as_bf16(state: torch.Tensor) -> torch.Tensor:
    """Clear bit 7 of each float32 state word, so its pages read back finite as bf16.

    Only needed when attention reads its K/V from the pool pages it shares with
    the DeltaNet states (``Qwen3_5ForCausalLM.bind_kv_cache`` decides): a page
    attention gets can still hold a DeltaNet state, and its tail past the
    sequence's last token is read (and masked) by the decode attention. Read as
    bf16, the low half of a float32 word is NaN or infinite when its bits 14..7
    are all set, and ``0 * NaN`` in ``attn @ v`` NaNs the row. With bit 7 clear
    (a change of at most 2**-16 of the value) both halves of every finite word
    are finite bf16. Zeroing the pages instead, when attention first writes
    them, cost 10 ms per decode step at batch 1 (two NKI row-kernel calls per
    attention layer).
    """
    if state.dtype != torch.float32:
        return state
    return (state.view(torch.int32) & ~0x80).view(torch.float32)


class Qwen3_5GatedDeltaNet(nn.Module):
    """Gated DeltaNet mixer, TP-sharded over value heads.

    The input projections are column-parallel and ``out_proj`` is row-parallel.
    Prefill all-gathers the sequence-parallel input and reduce-scatters the
    output; decode all-reduces it.
    """

    def __init__(self, config: Qwen3_5TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_name = f"layers.{layer_idx}.linear_attn"
        self.dtype = config.torch_dtype
        self.state_dtype = config.ssm_dtype
        self.rms_norm_eps = config.rms_norm_eps
        self.hidden_size = config.hidden_size
        self.conv_kernel_size = config.linear_conv_kernel_dim

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        # Once the world is wider than the key-head count, ``world // heads``
        # consecutive ranks share a key head; q and k are pure recurrence inputs,
        # so duplicating them changes no arithmetic.
        global_k_heads = config.linear_num_key_heads
        global_v_heads = config.linear_num_value_heads
        for name, heads in (
            ("linear_num_key_heads", global_k_heads),
            ("linear_num_value_heads", global_v_heads),
        ):
            if max(heads, self.world_size) % min(heads, self.world_size):
                raise ValueError(
                    f"{name}={heads} and tp_size={self.world_size} must divide one "
                    f"another; neither sharding nor replication applies"
                )
        if global_v_heads < self.world_size:
            raise NotImplementedError(
                f"tp_size={self.world_size} exceeds linear_num_value_heads="
                f"{global_v_heads}; replicating value heads would make out_proj's "
                f"row shards overlap and the tp all-reduce would double-count them."
            )
        self.k_replicas = max(1, self.world_size // global_k_heads)
        self.num_k_heads = max(1, global_k_heads // self.world_size)
        self.num_v_heads = global_v_heads // self.world_size
        if self.num_v_heads % self.num_k_heads:
            raise ValueError(
                f"per-rank value heads ({self.num_v_heads}) must be a multiple of "
                f"per-rank key heads ({self.num_k_heads})"
            )
        self.num_v_groups = self.num_v_heads // self.num_k_heads

        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim

        global_key_dim = global_k_heads * self.head_k_dim
        global_value_dim = global_v_heads * self.head_v_dim
        # The q and k segments of ``in_proj_qkv``/``conv1d`` are cut into as many
        # shards as there are key heads, and replicated across the rest.
        qkv_segment_shards = (
            self.world_size // self.k_replicas,
            self.world_size // self.k_replicas,
            self.world_size,
        )

        self.in_proj_qkv_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.conv_dim, dtype=self.dtype)
        )
        self.in_proj_z_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.value_dim, dtype=self.dtype)
        )
        # ``b`` (update strength) and ``a`` (decay) are both [num_v_heads, hidden]
        # and shard identically, so they ride in one projection.
        self.in_proj_ba_weight = nn.Parameter(
            torch.empty(self.hidden_size, 2 * self.num_v_heads, dtype=self.dtype)
        )
        self.conv1d_weight = nn.Parameter(
            torch.empty(self.conv_dim, self.conv_kernel_size, dtype=self.dtype)
        )
        # Kept in float32: they feed a softplus/exp that decides how fast the
        # state decays, and bf16 rounding there is visible over long sequences.
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        self.norm_weight = nn.Parameter(torch.empty(self.head_v_dim, dtype=self.dtype))
        self.out_proj_weight = nn.Parameter(
            torch.empty(self.value_dim, self.hidden_size, dtype=self.dtype)
        )

        # Bound by ``bind_state`` (Model Runner V2 recurrent state cache).
        self.state_cache_bases: tuple[torch.Tensor, ...] = ()
        self.state_cache_layout = None
        # Whether attention may read these pages as K/V (see ``_finite_as_bf16``);
        # set by ``Qwen3_5ForCausalLM.bind_kv_cache``.
        self.state_pages_read_as_kv = True
        # Constant mask of the NKI prefill kernel, set by the model at weight load.
        self.gdn_mask_pack: torch.Tensor | None = None

        set_weight_loader(
            self.in_proj_qkv_weight,
            _segment_shard_loader(
                (global_key_dim, global_key_dim, global_value_dim),
                self.world_size,
                segment_shards=qkv_segment_shards,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.in_proj_z_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=self.value_dim,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        set_weight_loader(
            self.in_proj_ba_weight,
            _stacked_shard_loader(self.world_size, is_storage_transposed=True),
        )
        set_weight_loader(
            self.conv1d_weight,
            _segment_shard_loader(
                (global_key_dim, global_key_dim, global_value_dim),
                self.world_size,
                segment_shards=qkv_segment_shards,
                is_storage_transposed=False,
                squeeze_dim=1,
            ),
        )
        for param in (self.dt_bias, self.A_log):
            set_weight_loader(
                param,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=global_v_heads // self.world_size,
                    num_shards=self.world_size,
                ),
            )
        set_weight_loader(
            self.out_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.value_dim,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # ── State cache ──────────────────────────────────────────────────────

    def bind_state(self, views: list[torch.Tensor]) -> None:
        """Bind this layer's ``[pages, H, Dk, Dv]`` and ``[pages, rows, conv_dim]`` views."""
        bases, layout = prepare_mamba_state_cache_access(views)
        self.state_cache_bases = tuple(bases)
        self.state_cache_layout = layout
        self._v6p = None
        if DN_DECODE_V6P:
            self._v6p = self._prepare_v6p()
        if self.layer_idx == 0:
            from vllm.logger import init_logger

            init_logger(__name__).info(
                "DeltaNet state cache: bases %s, layout %s, v6p %s",
                [(tuple(b.shape), b.dtype) for b in self.state_cache_bases], layout, self._v6p,
            )

    def _prepare_v6p(self):
        """Geometry of the recurrent state for ``kernels/deltanet_decode_v6p.py``, or None.

        The kernel addresses page ``p``'s ``[dk, H, dv]`` state at ``p * stride + off`` of the
        float32 carrier viewed as ``[numel / stride, stride]``."""
        from vllm_neuron.functional.recurrent_state import _state_layout_in_base

        base_index, dtype, shape, stride, offset = self.state_cache_layout[0]
        base = self.state_cache_bases[base_index]
        if dtype != torch.float32 or base.dtype != torch.float32:
            return None
        if tuple(shape[1:]) != (self.head_k_dim, self.num_v_heads, self.head_v_dim):
            return None
        if self.head_k_dim != 128 or self.head_v_dim != 128:
            return None
        (_, _), (page_stride, _), base_off = _state_layout_in_base(base, dtype, shape, stride, offset)
        if base.numel() % page_stride:
            return None
        from .kernels import deltanet_decode_v6p

        geometry = (base.numel() // page_stride, page_stride, base_off % page_stride, self.num_v_heads)
        deltanet_decode_v6p.prepare(*geometry)
        return base_index, geometry, base_off // page_stride

    def _read_states(self, meta: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Read ``(conv [B, K-1, conv_dim], recurrent [B, H, Dk, Dv])``; cold rows read zeros."""
        page_ids = meta["recurrent_state_read_page_ids"].to(torch.int32)
        cold = meta.get("recurrent_state_cold")
        if cold is None:
            cold = ~meta["recurrent_state_read_valid"].to(torch.bool)
        rec, conv = read_mamba_state_pages(
            self.state_cache_bases, self.state_cache_layout, page_ids, cold=cold
        )
        # The conv window is the first K-1 rows of a padded conv page. Take them
        # from the flattened rows: on SDK 2.34 a row slice of the row-kernel read
        # (``conv[:, :K-1]``, narrow, index) returns wrong values for rows 3-7 of
        # every 8 once B > 4 (397B-A17B at TP 64, the one shape whose conv page is
        # padded); the flat slice is exact.
        window = self.conv_kernel_size - 1
        rows = conv.shape[0]
        conv = conv.reshape(rows, -1)[:, : window * conv.shape[-1]].reshape(rows, window, conv.shape[-1])
        if DN_DECODE_V6P:  # stored [dk, H, dv]
            rec = rec.transpose(-3, -2)
        # The recurrence runs in float32 whatever the state dtype of the cache.
        return conv, rec.float()

    def _write_state_columns(
        self, meta: dict, conv: torch.Tensor, rec: torch.Tensor
    ) -> None:
        """Write the state checkpoints of each row in one call.

        ``conv`` is ``[B, C, K-1, conv_dim]`` and ``rec`` ``[B, C, H, Dk, Dv]``
        (or ``[B, K-1, conv_dim]`` / ``[B, H, Dk, Dv]`` for one column); column
        ``c`` goes to ``recurrent_state_write_page_ids[:, c]``. The columns are
        what the recurrent metadata asks for (``vllm_neuron.model.kv_cache``):
        the final state alone (C=1), a prefix-caching prefill checkpoint and the
        final state (C=2), or the state after each token of a speculative verify
        row (C=1+K). A column the step does not keep points to the null page,
        which the write skips.
        """
        page_ids = meta["recurrent_state_write_page_ids"].to(torch.int32)
        columns = rec.shape[1] if rec.dim() == 5 else 1
        if page_ids.shape[1] != columns:
            raise ValueError(
                f"{self.layer_name}: {page_ids.shape[1]} state write columns for "
                f"{columns} checkpoints"
            )
        pad = self.state_cache_layout[1][2][1] - conv.shape[-2]  # conv rows past the window
        conv = conv.to(self.state_dtype)
        if pad:
            conv = torch.cat([conv, conv.new_zeros(*conv.shape[:-2], pad, conv.shape[-1])], dim=-2)
        rec = rec.to(self.state_dtype)
        if DN_DECODE_V6P:  # stored [dk, H, dv]
            rec = rec.transpose(-3, -2).contiguous()
        if self.state_pages_read_as_kv:
            rec, conv = _finite_as_bf16(rec), _finite_as_bf16(conv)
        write_mamba_state_pages(
            self.state_cache_bases, self.state_cache_layout, page_ids, (rec, conv)
        )

    def _write_states(self, meta: dict, conv: torch.Tensor, rec: torch.Tensor) -> None:
        """Write the final state of each row (``conv [B, K-1, C]``, ``rec [B, H, Dk, Dv]``)."""
        if meta.get(RECURRENT_STATE_CHECKPOINT_EACH_TOKEN, False):
            raise NotImplementedError(
                f"{self.layer_name}: per-token recurrent state checkpoints "
                "(speculative decoding) are not supported yet."
            )
        self._write_state_columns(meta, conv, rec)

    # ── Shared pieces ────────────────────────────────────────────────────

    @staticmethod
    def _tail_rows(
        rows_in: torch.Tensor, is_real: torch.Tensor, count: int
    ) -> torch.Tensor:
        """The last ``count`` real rows of ``rows_in``, without dynamic indexing.

        The obvious implementation — count the real tokens, then
        ``index_select`` at ``L - count .. L - 1`` — **silently miscompiles on
        Neuron**. Measured with a device probe: the device result is
        unrelated to the CPU one (relative error 1.5) while compiling without
        complaint. The index is data-dependent (it comes from a device-side
        ``sum``), and that is the part the compiler gets wrong.

        So select by *arithmetic* instead. With ``r[t] = 1`` for ``t < L``,
        ``r[t] - r[t+1]`` is a one-hot at ``t == L - 1``; shifting that left by
        ``k`` moves it to ``t == L - 1 - k``. Stacking the shifts gives a
        ``[count, T]`` selector matrix, and one matmul picks the rows. Every
        index is a compile-time constant.

        Rows that would fall before the start of the sequence (a prompt shorter
        than ``count``) come out zero on their own: the shift pushes the one-hot
        off the front. That matches a sequence starting from a cold state.
        """
        real = is_real.to(rows_in.dtype)
        # 1 at t == L - 1. F.pad supplies the r[T] == 0 the difference needs.
        onehot_last = real - F.pad(real[1:], (0, 1))
        selector = torch.stack(
            [
                F.pad(onehot_last[count - 1 - j :], (0, count - 1 - j))
                if count - 1 - j
                else onehot_last
                for j in range(count)
            ]
        )
        return selector @ rows_in


    def build_decode_weights(self) -> None:
        """DN_QKVZ_FUSED: one contiguous ``[qkv | z | ba | 0]`` copy of the input projections for
        decode, zero-padded to a multiple of 512 columns (at its own width the fused matmul
        compiles to a much slower schedule)."""
        if not DN_QKVZ_FUSED:
            return
        parts = [self.in_proj_qkv_weight, self.in_proj_z_weight, self.in_proj_ba_weight]
        width = sum(p.shape[1] for p in parts)
        pad = (-width) % 512
        dev = parts[0].device
        if dev.type == "meta":
            w = torch.empty(self.hidden_size, width + pad, dtype=self.dtype, device=dev)
        else:
            cpu = [p.detach().cpu() for p in parts]
            cpu.append(torch.zeros(self.hidden_size, pad, dtype=self.dtype))
            w = torch.cat(cpu, dim=1).contiguous().to(dev)
        self.qkvz_dec_weight = nn.Parameter(w, requires_grad=False)

    def _project(self, hidden_states: torch.Tensor, decode: bool = False):
        """``hidden -> (qkv, z, b, a)``. ``b``/``a`` are the raw gate inputs."""
        hidden_states = hidden_states.to(self.dtype)
        if decode and getattr(self, "qkvz_dec_weight", None) is not None:
            out = hidden_states @ self.qkvz_dec_weight
            c, vd, nv = self.conv_dim, self.value_dim, self.num_v_heads
            return (out[..., :c], out[..., c : c + vd], out[..., c + vd : c + vd + nv],
                    out[..., c + vd + nv : c + vd + 2 * nv])
        qkv = hidden_states @ self.in_proj_qkv_weight
        z = hidden_states @ self.in_proj_z_weight
        ba = hidden_states @ self.in_proj_ba_weight
        # Plain slices: ``Tensor.split`` along the last dim miscompiles on Neuron.
        num_v = self.num_v_heads
        return qkv, z, ba[..., :num_v], ba[..., num_v:]

    def _gates(self, b: torch.Tensor, a: torch.Tensor):
        """``(beta, g)`` in float32: ``sigmoid(b)`` and ``-exp(A_log) * softplus(a + dt_bias)``."""
        beta = b.float().sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        return beta, g

    def _split_heads(self, mixed: torch.Tensor, leading: tuple[int, ...]):
        """Post-conv ``[*leading, conv_dim]`` -> q, k ``[*leading, Hk, Dk]`` and v ``[*leading, Hv, Dv]``."""
        key_dim, value_dim = self.key_dim, self.value_dim
        q = mixed[..., :key_dim].reshape(*leading, self.num_k_heads, self.head_k_dim)
        k = mixed[..., key_dim : 2 * key_dim].reshape(
            *leading, self.num_k_heads, self.head_k_dim
        )
        v = mixed[..., 2 * key_dim : 2 * key_dim + value_dim].reshape(
            *leading, self.num_v_heads, self.head_v_dim
        )
        return q, k, v

    def _conv(self, qkv: torch.Tensor, conv_state: torch.Tensor) -> torch.Tensor:
        """Causal depthwise conv + SiLU of ``[B, conv_dim, T]`` after ``conv_state``."""
        if gdn_conv1d_reject_reason(qkv, conv_state, self.conv_kernel_size) is None:
            return gdn_conv1d(qkv, self.conv1d_weight, conv_state)
        seq = qkv.shape[-1]
        padded = torch.cat([conv_state.to(qkv.dtype), qkv], dim=-1)
        out = padded[..., :seq] * self.conv1d_weight[:, :1]
        for tap in range(1, self.conv_kernel_size):
            out = out + padded[..., tap : tap + seq] * self.conv1d_weight[:, tap : tap + 1]
        return F.silu(out)

    def _gated_norm(self, core: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """HF ``Qwen3_5RMSNormGated`` over ``[N, Hv, Dv]``: normalise, scale, gate by ``silu(z)``."""
        core = core.float()
        core = core * torch.rsqrt(core.pow(2).mean(-1, keepdim=True) + self.rms_norm_eps)
        core = self.norm_weight * core.to(self.dtype)
        core = core * F.silu(z.reshape_as(core).float())
        return core.to(self.dtype).reshape(-1, self.value_dim)

    # ── Forward ──────────────────────────────────────────────────────────

    def forward(self, hidden_states, positions, attn_metadata):
        meta = attn_metadata[self.layer_name]
        if meta["max_query_len"] <= meta["decode_token_threshold"]:
            return self.forward_decode(hidden_states, meta)
        if self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
        output = self.forward_prefill(hidden_states, positions, meta)
        if self.world_size > 1:
            output = self.tp_group.reduce_scatter(output, dim=0)
        return output.contiguous()

    def forward_prefill(self, hidden_states, positions, meta) -> torch.Tensor:
        """Prefill one sequence (one chunk of it) from its cached state.

        The runner pads the chunk with the last position (or zero), so a token
        is real iff ``positions[i] - positions[0] == i``. Pads get zero q/k/v and
        no-op gates, so the final state is the state after the last real token.
        """
        nseq = meta["block_table_tensor"].shape[0]
        if nseq > 1:
            return self._forward_prefill_multi(hidden_states, positions, meta, nseq)
        num_tokens = hidden_states.shape[0]
        token_idx = torch.arange(num_tokens, device=positions.device, dtype=positions.dtype)
        is_real = (positions - positions[0]) == token_idx
        real = is_real.to(torch.float32).unsqueeze(-1)

        qkv, z, b, a = self._project(hidden_states)
        qkv = qkv * real.to(qkv.dtype)
        conv_prev, state = self._read_states(meta)  # [1, K-1, C], [1, H, Dk, Dv]
        conv_prev = conv_prev.to(qkv.dtype)

        mixed = self._conv(qkv.t().unsqueeze(0), conv_prev.transpose(1, 2))[0].t()  # [T, C]
        q, k, v = self._split_heads(mixed, (1, num_tokens))
        beta, g = self._gates(b, a)
        beta, g = (beta * real).unsqueeze(0), (g * real).unsqueeze(0)  # [1, T, Hv]

        # Prefix caching (vLLM's align mode): the state after the first
        # ``offset`` tokens of the chunk is kept too, in write column 0 (the
        # final state goes to column 1). The offset is a multiple of
        # ``state_prefill_checkpoint_alignment`` (the kernel's chunk), so the
        # saved state is the one a cold prefill holds there. Offset 0 = none,
        # and column 0 is then the null page.
        offsets = meta.get("recurrent_state_prefill_checkpoint_offsets")
        if offsets is not None:
            offsets = offsets.reshape(-1)[:1]  # one sequence per prefill
        if self.gdn_mask_pack is not None and gdn_prefill_reject_reason(q, v) is None:
            core, new_state = gdn_prefill(
                q, k, v, g, beta, state, self.gdn_mask_pack, checkpoint_offsets=offsets
            )
        else:
            q, k = repeat_gdn_key_heads(q, k, self.num_v_heads)
            core, new_state = chunked_gated_delta_rule(
                q, k, v, g, beta, initial_state=state, chunk_size=_TORCH_CHUNK,
                checkpoint_offsets=offsets,
            )

        # The new conv window: the pre-conv rows of the last K-1 real tokens,
        # continuing the cached window. At a checkpoint, the last K-1 of the
        # tokens before the offset (same arithmetic selection, no dynamic index).
        window = self.conv_kernel_size - 1
        ones = torch.ones(window, dtype=is_real.dtype, device=is_real.device)
        rows_in = torch.cat([conv_prev[0], qkv], dim=0)
        new_conv = self._tail_rows(rows_in, torch.cat([ones, is_real]), window)
        if offsets is None:
            self._write_states(meta, new_conv.unsqueeze(0), new_state)
        else:
            before = is_real & (token_idx < offsets.to(token_idx.dtype))
            ckpt_conv = self._tail_rows(rows_in, torch.cat([ones, before]), window)
            self._write_state_columns(
                meta, torch.stack([ckpt_conv, new_conv]).unsqueeze(0), new_state
            )

        core = self._gated_norm(core.reshape(num_tokens, self.num_v_heads, self.head_v_dim), z)
        return core @ self.out_proj_weight

    def _forward_prefill_multi(self, hidden_states, positions, meta, nseq) -> torch.Tensor:
        """``forward_prefill`` for ``nseq`` whole prompts in one step (multi_prefill): prompt
        ``i`` owns tokens ``[i * per, (i + 1) * per)``, padded at its end. The projections run
        once over all tokens; the conv, the delta rule and the state hand-over per prompt, each
        exactly as ``forward_prefill`` does for one prompt."""
        num_tokens = hidden_states.shape[0]
        per = num_tokens // nseq
        assert per * nseq == num_tokens
        offsets = meta.get("recurrent_state_prefill_checkpoint_offsets")
        assert offsets is None, "multi-prompt prefill does not keep prefix-cache checkpoints"
        qkv_all, z_all, b_all, a_all = self._project(hidden_states)
        conv_prev_all, state_all = self._read_states(meta)  # [n, K-1, C], [n, H, Dk, Dv]
        token_idx = torch.arange(per, device=positions.device, dtype=positions.dtype)
        window = self.conv_kernel_size - 1
        outs, convs, finals = [], [], []
        for i in range(nseq):
            lo, hi = i * per, (i + 1) * per
            pos = positions[lo:hi]
            is_real = (pos - pos[0]) == token_idx
            real = is_real.to(torch.float32).unsqueeze(-1)
            qkv = qkv_all[lo:hi] * real.to(qkv_all.dtype)
            conv_prev = conv_prev_all[i : i + 1].to(qkv.dtype)
            mixed = self._conv(qkv.t().unsqueeze(0), conv_prev.transpose(1, 2))[0].t()
            q, k, v = self._split_heads(mixed, (1, per))
            beta, g = self._gates(b_all[lo:hi], a_all[lo:hi])
            beta, g = (beta * real).unsqueeze(0), (g * real).unsqueeze(0)
            state = state_all[i : i + 1]
            if self.gdn_mask_pack is not None and gdn_prefill_reject_reason(q, v) is None:
                core, new_state = gdn_prefill(q, k, v, g, beta, state, self.gdn_mask_pack)
            else:
                q, k = repeat_gdn_key_heads(q, k, self.num_v_heads)
                core, new_state = chunked_gated_delta_rule(
                    q, k, v, g, beta, initial_state=state, chunk_size=_TORCH_CHUNK
                )
            ones = torch.ones(window, dtype=is_real.dtype, device=is_real.device)
            rows_in = torch.cat([conv_prev[0], qkv], dim=0)
            convs.append(self._tail_rows(rows_in, torch.cat([ones, is_real]), window))
            finals.append(new_state.reshape(self.num_v_heads, self.head_k_dim, self.head_v_dim))
            outs.append(self._gated_norm(core.reshape(per, self.num_v_heads, self.head_v_dim), z_all[lo:hi]))
        self._write_states(meta, torch.stack(convs), torch.stack(finals))
        return torch.cat(outs, dim=0) @ self.out_proj_weight

    def _forward_decode_v6p(self, hidden_states, meta, rows) -> torch.Tensor:
        """``forward_decode`` with the recurrence in ``kernels/deltanet_decode_v6p.py``: the
        recurrent states are read and written in place by page id; the conv windows go
        through the row kernels (conv entry of the layout only)."""
        from vllm_neuron.model.kv_cache import mamba_state_page_ids

        from .kernels.deltanet_decode_v6p import deltanet_decode_v6p

        base_index, geometry, page_shift = self._v6p
        layout = self.state_cache_layout
        num_pages = int(layout[0][2][0])
        qkv, z, b, a = self._project(hidden_states, decode=True)

        read_table = meta["recurrent_state_read_page_ids"]
        write_table = meta["recurrent_state_write_page_ids"]
        if write_table.shape[1] != 1:
            raise ValueError(f"{self.layer_name}: {write_table.shape[1]} write columns in decode")
        rid = mamba_state_page_ids(read_table.to(torch.int32), num_pages)[:, 0]
        wid = mamba_state_page_ids(write_table.to(torch.int32), num_pages)[:, 0]
        cold = meta.get("recurrent_state_cold")
        if cold is None:
            cold = ~meta["recurrent_state_read_valid"].to(torch.bool)
        rvalid = (rid > 0) & ~cold.reshape(-1).to(torch.bool)
        wvalid = wid > 0

        (conv,) = read_mamba_state_pages(
            self.state_cache_bases, (layout[1],), read_table.to(torch.int32), cold=cold
        )
        window = self.conv_kernel_size - 1
        conv = conv.reshape(rows, -1)[:, : window * conv.shape[-1]].reshape(rows, window, conv.shape[-1])
        conv_prev = conv.to(qkv.dtype)
        w = self.conv1d_weight
        mixed = qkv * w[:, window]
        for tap in range(window):
            mixed = mixed + conv_prev[:, tap] * w[:, tap]
        mixed = F.silu(mixed)
        q, k, v = self._split_heads(mixed, (rows, 1))
        q, k = repeat_gdn_key_heads(q, k, self.num_v_heads)  # [rows, 1, H, dk]
        q = l2norm_f32(q.float()) * (self.head_k_dim**-0.5)
        k = l2norm_f32(k.float())
        beta, g = self._gates(b, a)  # [rows, H]
        H = self.num_v_heads
        core = deltanet_decode_v6p(
            self.state_cache_bases[base_index],
            geometry,
            rid + page_shift,
            wid + page_shift,
            q.reshape(rows, H, -1),
            k.reshape(rows, H, -1),
            v.float().reshape(rows, H, -1),
            beta * wvalid.view(rows, 1).float(),
            g.exp(),
            rvalid.view(rows, 1).float().expand(rows, H),
        )
        core = self._gated_norm(core, z)

        new_conv = torch.cat([conv_prev[:, 1:], qkv.unsqueeze(1)], dim=1).to(self.state_dtype)
        pad = layout[1][2][1] - new_conv.shape[-2]
        if pad:
            new_conv = torch.cat([new_conv, new_conv.new_zeros(rows, pad, new_conv.shape[-1])], dim=-2)
        write_mamba_state_pages(self.state_cache_bases, (layout[1],), write_table.to(torch.int32), (new_conv,))

        output = core @ self.out_proj_weight
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output

    def forward_decode(self, hidden_states, meta) -> torch.Tensor:
        """One recurrent step for each row of the batch."""
        rows = meta["block_table_tensor"].shape[0]
        if hidden_states.shape[0] != rows:
            raise NotImplementedError(
                f"{self.layer_name}: decode takes one token per request, got "
                f"{hidden_states.shape[0]} tokens for {rows} requests."
            )
        # (pages attention may read as K/V would need the bf16-finite bit clear: not done in the kernel)
        if (
            self._v6p is not None
            and not self.state_pages_read_as_kv
            and not meta.get(RECURRENT_STATE_CHECKPOINT_EACH_TOKEN, False)
        ):
            return self._forward_decode_v6p(hidden_states, meta, rows)
        qkv, z, b, a = self._project(hidden_states, decode=True)
        conv_prev, state = self._read_states(meta)  # [B, K-1, C]
        conv_prev = conv_prev.to(qkv.dtype)

        # The conv of one token is K multiply-adds per channel: torch taps over
        # the contiguous [K-1, C] window are cheaper here than the conv kernel.
        w = self.conv1d_weight
        last = self.conv_kernel_size - 1
        mixed = qkv * w[:, last]
        for tap in range(last):
            mixed = mixed + conv_prev[:, tap] * w[:, tap]
        mixed = F.silu(mixed)  # [B, C]
        q, k, v = self._split_heads(mixed, (rows, 1))
        # The decode kernel spreads its ``rows * heads`` rows over the logical
        # cores; with fewer rows than cores it would compile as an LNC 1 kernel
        # in an LNC 2 graph, which the compiler rejects (NCC_EVRF066). That is
        # batch 1 with one value head per rank (397B-A17B at TP 64).
        if (
            rows * self.num_v_heads >= get_logical_nc_config()
            and gdn_decode_reject_reason(q, v, self.rms_norm_eps) is None
        ):
            core, new_state = gdn_decode(
                q, k, v,
                a.reshape(rows, 1, -1), b.reshape(rows, 1, -1),
                z.reshape(rows, 1, self.num_v_heads, self.head_v_dim),
                self.A_log, self.dt_bias, self.norm_weight, state,
            )
            core = core.reshape(rows, self.value_dim).to(self.dtype)
        else:
            beta, g = self._gates(b, a)
            q, k = repeat_gdn_key_heads(q, k, self.num_v_heads)
            core, new_state = recurrent_gated_delta_rule(
                q, k, v, g.unsqueeze(1), beta.unsqueeze(1), initial_state=state
            )
            core = self._gated_norm(core.reshape(rows, self.num_v_heads, self.head_v_dim), z)

        new_conv = torch.cat([conv_prev[:, 1:], qkv.unsqueeze(1)], dim=1)
        self._write_states(meta, new_conv, new_state)

        output = core @ self.out_proj_weight
        if self.world_size > 1:
            self.tp_group.all_reduce(output)
        return output
