"""Several whole-prompt prefills in one engine step (opt-in, env driven).

The Neuron scheduler runs one prefill per step. With ``VLLM_NEURON_MULTI_PREFILL=N``
(N > 1) it may put up to N prefills in one step, each padded to the same per-sequence
bucket ``VLLM_NEURON_MULTI_PREFILL_SEQ`` (default 1024). A step of n (2 <= n <= N)
prefills runs one compiled graph of ``n * SEQ`` tokens and n request rows: the prefill
buckets ``n * SEQ`` (which must be configured) are compiled as these n-row graphs
(instead of one ``n * SEQ``-token sequence), so the model must handle several sequences in one prefill (Qwen3.5 does,
per sequence for the attention / DeltaNet core and batched for everything else).

When to batch (the trade: a batched step finishes both prompts at its end, which moves
the earlier one's first token later but removes one prefill stall from its decode):
an idle engine may hold a lone prompt for up to ``VLLM_NEURON_MULTI_PREFILL_WAIT_MS`` after
its arrival while more prompts of a burst arrive; a second prefill joins the step only when at least ``MIN_RUNNING`` requests are
already decoding and at most ``MAX_WAITING`` requests (including it) are waiting.
"""

import os


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


MAX_PREFILLS = max(1, _int("VLLM_NEURON_MULTI_PREFILL", 1))
SEQ_BUCKET = _int("VLLM_NEURON_MULTI_PREFILL_SEQ", 1024)
MAX_WAITING = _int("VLLM_NEURON_MULTI_PREFILL_MAX_WAITING", 1 << 30)
MIN_RUNNING = _int("VLLM_NEURON_MULTI_PREFILL_MIN_RUNNING", 0)
# Batching delay: an idle engine holds a lone batchable prompt up to this long after its
# arrival, so that the prompts of a burst that arrive a few ms apart share a prefill step.
WAIT_S = _int("VLLM_NEURON_MULTI_PREFILL_WAIT_MS", 0) / 1000.0
# also hold while requests are decoding (they keep decoding meanwhile)
WAIT_RUNNING = _int("VLLM_NEURON_MULTI_PREFILL_WAIT_RUNNING", 0) == 1
# idle engine: hold until a whole burst (max_num_seqs prompts) waits, not just one prefill batch,
# so the later prompts are queued before the next step is scheduled
WAIT_ALL = _int("VLLM_NEURON_MULTI_PREFILL_WAIT_ALL", 0) == 1


def enabled() -> bool:
    return MAX_PREFILLS > 1


def reqs_for_bucket(bucket_size: int) -> int:
    """Request rows of the compiled prefill graph for ``bucket_size`` tokens."""
    if enabled() and bucket_size % SEQ_BUCKET == 0 and 2 <= bucket_size // SEQ_BUCKET <= MAX_PREFILLS:
        return bucket_size // SEQ_BUCKET
    return 1
