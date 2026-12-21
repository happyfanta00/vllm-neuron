# SPDX-License-Identifier: Apache-2.0
"""Two switches for building a candidate on one machine and measuring it on another.

Both are off by default; a build and its measurement must use the same settings.

``VLLM_NEURON_PRECOMPILE_DIR_BY_RANK=1``: name each rank's precompile package
directory after the rank, not after the NeuronCores the rank runs on.

    Lite puts ``cores_<NEURON_RT_VISIBLE_CORES>`` into the package path
    (``cache_artifact._resolve_package_element``), so a package prepared for
    cores 16-23 is not found by a server on cores 0-7, which then traces every
    graph again without an error. vLLM Neuron already gives every rank its own
    ``TORCHINDUCTOR_CACHE_DIR`` (``<fingerprint>/dp_<i>/rank_<k>``), so within
    one server the core element adds nothing. It only separates two servers that
    share one cache root and one fingerprint; with this switch such servers must
    use separate package directories (for example one mount namespace each).

``VLLM_NEURON_NO_COMPILE=1``: fail instead of tracing or compiling a graph.

    For a measurement machine: every graph must come from a precompile package
    and its NEFF from the NEFF cache. Without the switch a package that does not
    cover a graph, a guard that does not pass (for example after a source file
    changed), or a missing package makes the server trace and compile that
    graph and serve normally, so the measurement may not be of the build that
    was prepared. With the switch the first such graph raises
    ``NoCompileError`` naming the rank and the graph's inputs. A restored graph
    whose NEFF is not in the cache already raises in Lite (and in the
    neff-args index patch).

    Every fresh trace on the native backend reaches ``_prepare_for_aot`` and
    then ``_fw_compiler`` (looked up at call time, and inherited by forked trace
    lanes); a package restore reaches neither.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_applied = False


class NoCompileError(RuntimeError):
    """A graph would be traced or compiled while VLLM_NEURON_NO_COMPILE=1."""


def precompile_dir_by_rank() -> bool:
    return os.environ.get("VLLM_NEURON_PRECOMPILE_DIR_BY_RANK", "0") == "1"


def no_compile() -> bool:
    return os.environ.get("VLLM_NEURON_NO_COMPILE", "0") == "1"


def _rank() -> str:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return str(dist.get_rank())
    except Exception:  # noqa: BLE001
        pass
    return os.environ.get("RANK", "?")


def _describe_inputs(items) -> str:
    """Shapes of a graph's inputs (the bucket shows in them), at most 8."""
    shapes = []
    for x in list(items)[:8]:
        shape = getattr(x, "shape", None)
        if shape is None:
            val = getattr(x, "meta", {}).get("example_value") if hasattr(x, "meta") else None
            shape = getattr(val, "shape", None)
        shapes.append(tuple(int(s) if str(s).isdigit() else str(s) for s in shape) if shape is not None else type(x).__name__)
    return repr(shapes)


def _install_rank_package_dir() -> bool:
    try:
        from libtorch_neuronx_lite._compiler.neuron_dynamo_backend import cache_artifact as ca

        original = ca._resolve_package_element
    except (ImportError, AttributeError) as e:
        logger.warning("VLLM_NEURON_PRECOMPILE_DIR_BY_RANK: Lite has no package element to patch: %s", e)
        return False
    if getattr(original, "_by_rank", False):
        return True

    def resolve_package_element():
        rank = _rank()
        if rank == "?":
            return original()
        return f"rank_{rank}"

    resolve_package_element._by_rank = True
    ca._resolve_package_element = resolve_package_element
    return True


def _install_no_compile() -> bool:
    try:
        from libtorch_neuronx_lite.compile import native_backend as nb

        orig_prepare = nb._prepare_for_aot
        orig_fw = nb._fw_compiler
    except (ImportError, AttributeError) as e:
        # Refuse to run: the switch promises no compile, and it cannot be kept.
        raise NoCompileError(f"VLLM_NEURON_NO_COMPILE=1, but Lite's native backend cannot be patched: {e}") from e
    if getattr(orig_prepare, "_no_compile", False):
        return True

    def fail(stage: str, inputs) -> None:
        msg = (f"VLLM_NEURON_NO_COMPILE=1: rank {_rank()} would {stage} a graph with inputs "
               f"{_describe_inputs(inputs)}. The precompile package does not cover it, or its guards did "
               "not pass (changed source, other configuration or environment), or there is no package. "
               "Build the candidate with this configuration first.")
        logger.error(msg)
        raise NoCompileError(msg)

    def prepare_for_aot(gm):
        fail("trace", [n for n in gm.graph.nodes if n.op == "placeholder"])
        return orig_prepare(gm)  # unreachable

    def fw_compiler(gm, example_inputs, options=None, pre_aot_analysis=None):
        fail("compile", example_inputs)
        return orig_fw(gm, example_inputs, options, pre_aot_analysis)  # unreachable

    prepare_for_aot._no_compile = True
    fw_compiler._no_compile = True
    nb._prepare_for_aot = prepare_for_aot
    nb._fw_compiler = fw_compiler
    return True


def apply_build_measure_patches() -> None:
    """Install the switches that are on (once per process)."""
    global _applied
    if _applied:
        return
    _applied = True
    if precompile_dir_by_rank() and _install_rank_package_dir():
        logger.info("Precompile package directories are named by rank (VLLM_NEURON_PRECOMPILE_DIR_BY_RANK=1).")
    if no_compile() and _install_no_compile():
        logger.info("No-compile mode: a graph that is not in the precompile package raises (VLLM_NEURON_NO_COMPILE=1).")
