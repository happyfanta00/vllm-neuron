# SPDX-License-Identifier: Apache-2.0
"""Environment switches for the Qwen3.5 port, in one place.

These are debugging and experiment controls, not tuning knobs: every default is
the shipped configuration, and each one exists because it answered a question
that cost a lot to answer otherwise. Keeping them together makes the debug
surface discoverable, and stops the two modules that need the same flag from
reading the environment independently.

Note the deliberate split between constants and functions. ``SEQUENCE_PARALLEL``
and ``ABLATE_MIXERS`` change the shape of the compiled graph, so they are read
once at import — a process runs one configuration. The NKI switches are read per
call, because ``probe_nki_deltanet.py`` flips them inside a single process to A/B
the two paths against each other.
"""

from __future__ import annotations

import os

# Sequence parallelism: the embedding scatters tokens across ranks and each
# mixer/MLP all-gathers on entry and reduce-scatters on exit. Setting
# VLLM_NEURON_QWEN35_DISABLE_SP=1 keeps the full sequence on every rank and
# all-reduces instead — mathematically equivalent, just more memory and
# bandwidth.
#
# Kept because SP is the one part of this model the CPU checks cannot exercise
# (they force world_size=1), so toggling it separates "the collectives are
# misplaced" from every other hypothesis in one device run. That is how the
# collectives were ruled out while hunting the split() miscompile.
SEQUENCE_PARALLEL = os.environ.get("VLLM_NEURON_QWEN35_DISABLE_SP") != "1"

# Mixer ablation, for comparing a *reduced* model between device and CPU. The
# output is meaningless text either way; only the agreement matters.
#
#   "all" (or "1")  drop every mixer, leaving embed -> (residual + MLP) x 24 ->
#                   norm -> lm_head. Isolates the "spine" that the per-layer CPU
#                   checks cannot cover at TP>1.
#   "delta"/"attn"  drop one mixer kind, to say which of the two is at fault.
#
# This is what proved the spine was correct on device and localised the bug to a
# mixer. Also used with ``probe_device_model.py --time`` to attribute prefill
# cost between the two mixer kinds.
ABLATE_MIXERS = os.environ.get("VLLM_NEURON_QWEN35_ABLATE_MIXERS", "")
if ABLATE_MIXERS == "1":
    ABLATE_MIXERS = "all"


# NKI DeltaNet decode step (``kernels/deltanet_decode.py``). QWEN3_5_DN_KERNEL=0
# keeps the torch recurrence. Read once at import: an environment lookup inside the
# traced forward becomes a Dynamo guard on the variable.
DN_DECODE_KERNEL = os.environ.get("QWEN3_5_DN_KERNEL", "1") == "1"

# NKI decode attention over the paged KV cache (``kernels/attn_decode.py``).
# QWEN3_5_ATTN_KERNEL=0 keeps the torch gather + attention.
ATTN_DECODE_KERNEL = os.environ.get("QWEN3_5_ATTN_KERNEL", "1") == "1"

# Project attention's query and gate halves of q_proj as two matmuls (strided views
# of the one weight) instead of one matmul split afterwards. Faster, but it
# changes the rounding of the projections (different accumulation tiling).
# "1": prefill and decode, "decode": decode only, "0": neither. On their own the two
# products are bit-identical to the single one, but in the full prefill graph the
# compiler's surrounding choices change, and with them the prefill's rounding.
_SPLIT_Q_GATE = os.environ.get("QWEN3_5_SPLIT_Q_GATE", "0")
SPLIT_Q_GATE = _SPLIT_Q_GATE in ("1", "decode")
SPLIT_Q_GATE_PREFILL = _SPLIT_Q_GATE == "1"

# DeltaNet decode projects qkv and z with ONE matmul over a contiguous [qkv | z]
# copy of the two weights (built after loading; costs ~2 GB of HBM per rank).
DN_QKVZ_FUSED = os.environ.get("QWEN3_5_DN_QKVZ_FUSED", "0") == "1"
# ... and in_proj_ba too ([qkv | z | ba], zero-padded to a multiple of 512 columns).
DN_BA_FUSED = DN_QKVZ_FUSED and os.environ.get("QWEN3_5_DN_BA_FUSED", "0") == "1"

# Extra neuronx-cc backend options for the decode graph (appended to
# --internal-backend-options), e.g. "--min-num-dma-engines-for-dge=16".
DECODE_BACKEND_OPTS = os.environ.get("QWEN3_5_DECODE_BACKEND_OPTS", "").strip()

# Prefill attention on nkilib's attention_cte kernel (head_dim 256 is within its
# limit, the plugin's flash_attention wrapper caps at 128). QWEN3_5_ATTN_PREFILL_KERNEL=0
# keeps the torch blocked attention.
ATTN_PREFILL_KERNEL = os.environ.get("QWEN3_5_ATTN_PREFILL_KERNEL", "1") == "1"

# Single-shot prefill when segmented prefill is off (the runner always passes a
# cached_seq_len tensor, 0 for a whole prompt): attention skips the prefix gather
# and DeltaNet the warm-state read. QWEN3_5_{ATTN,DN}_SINGLE_SHOT=0 keeps the
# chunk paths (the same results, a different rounding for attention).
ATTN_SINGLE_SHOT = os.environ.get("QWEN3_5_ATTN_SINGLE_SHOT", "1") == "1"
DN_SINGLE_SHOT = os.environ.get("QWEN3_5_DN_SINGLE_SHOT", "1") == "1"

# Single-shot prefill delta rule on the NKI kernel (kernels/deltanet_prefill.py, chunk 128).
DN_PREFILL_KERNEL = os.environ.get("QWEN3_5_DN_PREFILL_KERNEL", "0") == "1"

# DeltaNet decode kernel: the state's rank-1 update on the vector engine (the delta
# row broadcast by one ones-matmul per 4 heads) instead of a K=1 matmul per head.
DN_DECODE_VEC_OUTER = os.environ.get("QWEN3_5_DN_DECODE_VEC_OUTER", "0") == "1"

# DeltaNet decode (kernel path): all-reduce the block output in an NKI kernel
# (kernels/fused_ar.py) instead of the compiler's all-reduce. Step 1 of the fused
# DeltaNet + MLP kernel: checks that an in-kernel collective works at TP4 / LNC2.
DN_DECODE_AR_KERNEL = os.environ.get("QWEN3_5_DN_DECODE_AR_KERNEL", "0") == "1"

# DeltaNet decode front end (projection, conv, gates, L2 norms, page maps) in one NKI
# kernel (kernels/dn_front.py) ahead of the recurrence kernel. Fused-kernel step 3a.
# Builds a per-core head-aligned input projection copy in place of the [qkv | z] copy.
DN_FRONT_KERNEL = os.environ.get("QWEN3_5_DN_FRONT_KERNEL", "0") == "1"

# A whole DeltaNet decoder layer (input norm, mixer, out_proj, all-reduce, residual,
# post-attention norm, MLP, all-reduce, residual) of a decode step in one NKI kernel
# (kernels/dn_layer.py). Fused-kernel step 3c. Builds the same weight copies as
# DN_FRONT_KERNEL.
DN_LAYER_KERNEL = os.environ.get("QWEN3_5_DN_LAYER_KERNEL", "0") == "1"

# Recurrent state at an aligned page offset: it starts at row (half rows - 128 * core 0's value
# heads) instead of right after the conv window, so that each core's heads lie in one page
# half and its state DMAs are one per request (Qwen3_5GatedDeltaNet.bind_state).
DN_ALIGNED_STATE = os.environ.get("QWEN3_5_DN_ALIGNED_STATE", "0") == "1"

# Prefill with sequence parallelism: the MLP's down_proj and the DeltaNet out_proj with their
# reduce-scatter in one kernel (kernels/proj_ar.py), the reduce-scatter in token chunks that
# overlap the matmul of the next chunk.
PREFILL_PROJ_RS = os.environ.get("QWEN3_5_PREFILL_PROJ_RS", "0") == "1"

# Decode attention over the pages in use only (kernels/attn_decode_dyn.py: a device loop with a
# runtime page count and an online softmax) instead of every page of the block table.
ATTN_DECODE_DYN = os.environ.get("QWEN3_5_ATTN_DYN", "0") == "1"
# ... from this decode batch up: the device loop has ~40-50 us of fixed cost, so at TP8 it is
# slower than attn_decode.py at batch 2 (105 vs 50 us) and even at batch 8, faster at 16 (170 vs 220).
ATTN_DYN_MIN_BATCH = int(os.environ.get("QWEN3_5_ATTN_DYN_MIN_BATCH", "16"))

# Chunk length of the prefill delta rule (a power of two dividing the bucket).
DN_PREFILL_CHUNK = int(os.environ.get("QWEN3_5_DN_PREFILL_CHUNK", "64"))


def nki_delta_rule_enabled() -> bool:
    """Whether to use a vendored NKI kernel for the prefill delta rule.

    Opt **in**: measured on device, both vendored kernels are correct but slower
    than the batched torch path (0.43x for ``fused``, 0.08x for ``legacy``). See
    ``deltanet._nki_chunk_gated_delta_rule`` for the accounting.
    """
    return os.environ.get("VLLM_NEURON_QWEN35_ENABLE_NKI") == "1"


def nki_delta_rule_variant() -> str:
    """Which vendored kernel: ``"fused"`` (default) or ``"legacy"``.

    They differ in how they apply the in-chunk ``(I - A)^-1``; that difference is
    5.2x. Again see ``deltanet._nki_chunk_gated_delta_rule``.
    """
    variant = os.environ.get("VLLM_NEURON_QWEN35_NKI_VARIANT", "fused")
    if variant not in ("fused", "legacy"):
        raise ValueError(
            f"VLLM_NEURON_QWEN35_NKI_VARIANT must be 'fused' or 'legacy', "
            f"got {variant!r}"
        )
    return variant


__all__ = [
    "ABLATE_MIXERS",
    "ATTN_DECODE_KERNEL",
    "DN_DECODE_KERNEL",
    "SPLIT_Q_GATE",
    "SPLIT_Q_GATE_PREFILL",
    "DN_QKVZ_FUSED",
    "DN_BA_FUSED",
    "DECODE_BACKEND_OPTS",
    "ATTN_PREFILL_KERNEL",
    "ATTN_SINGLE_SHOT",
    "DN_SINGLE_SHOT",
    "DN_PREFILL_CHUNK",
    "DN_DECODE_VEC_OUTER",
    "DN_DECODE_AR_KERNEL",
    "DN_FRONT_KERNEL",
    "DN_LAYER_KERNEL",
    "DN_ALIGNED_STATE",
    "PREFILL_PROJ_RS",
    "ATTN_DECODE_DYN",
    "ATTN_DYN_MIN_BATCH",
    "DN_PREFILL_KERNEL",
    "SEQUENCE_PARALLEL",
    "nki_delta_rule_enabled",
    "nki_delta_rule_variant",
]
