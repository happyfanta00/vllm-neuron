# SPDX-License-Identifier: Apache-2.0
"""Register the Qwen3.5 architectures with vLLM.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in this
folder), so vLLM runs it in every process it starts (the frontend, the engine
core and each worker, also under ``vllm serve``) before it resolves the
architecture. An architecture that is registered only in a user's script
exists only in that process and in the processes it forks.
"""

ARCHITECTURES = (
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration",
)


def register() -> None:
    from vllm import ModelRegistry

    for arch in ARCHITECTURES:
        ModelRegistry.register_model(arch, f"qwen3_5.factory:{arch}")
    # Every process vllm serve starts validates the config, so the relaxation has
    # to be applied here too, not only in scripts/run.py.
    relax_head_divisibility()
    from .spmd_compile import install_leader_compile

    install_leader_compile()


def relax_head_divisibility() -> None:
    """Let the world be wider than the model's attention-head count.

    ``ModelConfig.verify_with_parallel_config`` rejects
    ``total_num_attention_heads % tensor_parallel_size != 0``, so a 32-head model
    cannot get 64 ranks even though the model does not need one head per rank.
    vLLM already replicates in the analogous case: ``get_num_kv_heads`` is
    ``max(1, total // tp)``. Only the query head count is checked for exact
    divisibility.

    Qwen3.5-397B-A17B needs 64 ranks to fit its weights (738 GiB of text-only
    parameters against 23.5 GiB per logical core) and has 32 query heads. The
    modules replicate the affected heads across ``tp // heads`` consecutive
    ranks (see ``Qwen3_5Attention.__init__`` and
    ``Qwen3_5GatedDeltaNet.__init__``).

    Relaxed only in the safe direction: the world must be a whole multiple of
    the head count, so every rank's shapes equal those of a legal narrower world.
    """
    from vllm.config.model import ModelConfig

    if getattr(ModelConfig, "_qwen3_5_relaxed_heads", False):
        return
    original_verify = ModelConfig.verify_with_parallel_config

    def padded_heads(arch, tp):
        """The padded query head count of Qwen3_5Attention.padded_heads, or None.

        When tp does not divide the query heads but is a multiple of the KV heads (27B at
        TP16: 24 query, 4 KV heads), each KV group's query heads are padded to a multiple of
        its tp / kv ranks: 24 -> 32 at TP16.
        """
        heads = arch.total_num_attention_heads
        kv = getattr(arch, "total_num_kv_heads", None) or 0
        if not heads or not kv or heads % tp == 0 or tp % kv or heads % kv:
            return None
        per_rank = -(-(heads // kv) // (tp // kv))
        return per_rank * tp

    def verify(self, parallel_config):
        arch = self.model_arch_config
        heads, tp = arch.total_num_attention_heads, parallel_config.tensor_parallel_size
        present = None
        if heads and tp > heads and tp % heads == 0:
            present = tp
        elif heads and padded_heads(arch, tp):
            present = padded_heads(arch, tp)
        if present is not None:
            # Present a count the check accepts, for the duration of the check.
            try:
                arch.total_num_attention_heads = present
                return original_verify(self, parallel_config)
            finally:
                arch.total_num_attention_heads = heads
        return original_verify(self, parallel_config)

    def get_num_attention_heads(self, parallel_config):
        arch = self.model_arch_config
        tp = parallel_config.tensor_parallel_size
        padded = padded_heads(arch, tp)
        heads = padded if padded else arch.total_num_attention_heads
        return max(1, heads // tp)

    ModelConfig.verify_with_parallel_config = verify
    ModelConfig.get_num_attention_heads = get_num_attention_heads
    ModelConfig._qwen3_5_relaxed_heads = True
