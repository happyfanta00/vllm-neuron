"""Switches of the Agent2-run18 optimizations ported onto the 0.32 / Model Runner V2 contrib.

Every switch defaults to off (the upstream behaviour). Read once at import: each one
changes the traced graph, and a process runs one configuration.
"""
from __future__ import annotations

import os

# Decode attention on kernels/attn_decode_b.py (batched softmax over one core's requests;
# the current token is read back from the cache). Needs block_size % 128 == 0 and a context
# that fits SBUF (small decode context buckets). QWEN3_5_ATTN_B_V2 is read by the kernel.
ATTN_DECODE_B = os.environ.get("QWEN3_5_ATTN_DECODE_B", "0") == "1"
# Deferred RMSNorm scale in decode: "mlp" (post-attention norm only) or "all".
NORM_DEFER = os.environ.get("QWEN3_5_NORM_DEFER", "")
# Extra neuronx-cc backend options for the decode / prefill graphs.
DECODE_BACKEND_OPTS = os.environ.get("QWEN3_5_DECODE_BACKEND_OPTS", "").strip()
PREFILL_BACKEND_OPTS = os.environ.get("QWEN3_5_PREFILL_BACKEND_OPTS", "").strip()
# DeltaNet decode: one fused [qkv | z | ba | pad] projection.
DN_QKVZ_FUSED = os.environ.get("QWEN3_5_DN_QKVZ_FUSED", "0") == "1"
# DeltaNet decode recurrence on kernels/deltanet_decode_v6p.py (state pages read / written
# in place by page id, fp32, [dk, H, dv] state layout).
DN_DECODE_V6P = os.environ.get("QWEN3_5_DN_DECODE_V6P", "0") == "1"
# Decode tail: the sampled-row gather inside the language model (one gather).
TAIL_GATHER = os.environ.get("QWEN3_5_TAIL_GATHER", "")
# Single-shot prefill attention on nkilib's attention_cte (Agent1; head_dim 256, one KV head per rank).
ATTN_PREFILL_KERNEL = os.environ.get("QWEN3_5_ATTN_PREFILL_KERNEL", "0") == "1"
# Prefill MLP of a multi-prompt prefill step on the device-local TP4 groups (a second, TP4-sharded
# copy of the MLP weights; each device runs the MLP of its own tokens): "multi".
PREFILL_MLP_TP4_MULTI = os.environ.get("QWEN3_5_PREFILL_MLP_TP4", "") == "multi"
