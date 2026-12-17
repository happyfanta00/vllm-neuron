# SPDX-License-Identifier: Apache-2.0
"""Restore each native graph's NEFF by graph AND compiler arguments.

Lite's native backend keys a graph on its structure and I/O shapes only
(``cache_key``), not on the per-graph compiler arguments. A precompile restore
finds the NEFF through ``native_neff_cache/cache_key_index/<cache_key>/<digest>``,
where ``<digest>`` covers the target, the compiler environment of the recording
process and the compiler version, but not the per-graph arguments: the record is
written after the per-graph flag scope has closed. The first compile of a graph
wins that entry. So when two compiles of one graph with different arguments
share a NEFF cache (for example a candidate that only changes the decode
compiler options), restoring the second one's package silently runs the first
one's NEFF.

This patch:

* tags every ``NeuronOutputCode`` with a digest of the compiler arguments it was
  compiled with (the tag is pickled into the precompile package);
* records, next to Lite's entry, an ``args-<digest>`` entry keyed by those
  arguments as well;
* on a restore, resolves a tagged graph through its ``args-`` entry only. A
  missing entry raises instead of falling back to the arguments-blind entry.

Untagged graphs (packages written before this patch) keep Lite's behaviour.
Remove the patch when Lite keys the restore index on the compiler arguments.
"""

import hashlib
import json
import logging
import os
import weakref

logger = logging.getLogger(__name__)

_applied = False
_ATTR = "compiler_args_digest"


def _digest(args) -> str:
    return hashlib.sha256(json.dumps(list(args)).encode()).hexdigest()


def apply_neff_args_index_patch() -> None:
    """Install the three wrappers on Lite's native backend (once per process).

    Example:
        >>> apply_neff_args_index_patch()  # doctest: +SKIP
    """
    global _applied
    if _applied:
        return
    try:
        from libtorch_neuronx_lite.compile import native_backend as nb

        orig_fw = nb._fw_compiler
        orig_record = nb._record_persistent_key
        orig_resolve = nb._resolve_neff
        nb._CACHE_KEY_ARGS, nb._key_index_dir, nb._determinant_digest, nb._neff_path  # noqa: B018
    except (ImportError, AttributeError) as e:
        logger.info("neff-args index: Lite native backend not patchable: %s", e)
        return

    def entry_path(cache_key: str, args_digest: str) -> str:
        name = hashlib.sha256(f"{nb._determinant_digest()}\x1f{args_digest}".encode()).hexdigest()
        return os.path.join(nb._key_index_dir(cache_key), f"args-{name}")

    def fw_compiler(gm, example_inputs, options=None, pre_aot_analysis=None):
        out = orig_fw(gm, example_inputs, options, pre_aot_analysis)
        args = nb._CACHE_KEY_ARGS.get(out.cache_key)
        if args is not None:
            setattr(out, _ATTR, _digest(args))
        return out

    def record_persistent_key(cache_key: str, persistent_key: str) -> None:
        orig_record(cache_key, persistent_key)
        args = nb._CACHE_KEY_ARGS.get(cache_key)
        if args is None:
            return
        path = entry_path(cache_key, _digest(args))
        if os.path.exists(path):
            return
        try:
            nb._write_atomic(path, persistent_key.encode())
        except OSError as e:
            logger.warning("neff-args index: could not write %s: %s", path, e)

    def resolve_neff(artifact):
        args_digest = getattr(artifact, _ATTR, None)
        if not getattr(artifact, "restored", False) or not args_digest:
            return orig_resolve(artifact)
        nb._configure_native_cache()
        path = entry_path(artifact.cache_key, args_digest)
        try:
            with open(path, "rb") as f:
                pk = f.read().decode().strip()
        except OSError:
            pk = ""
        if not pk:
            raise RuntimeError(
                f"No NEFF recorded for cache_key={artifact.cache_key} with its compiler "
                f"arguments (index entry {path} missing). The NEFF cache does not hold "
                "this compile of the graph; compile it again with the same arguments."
            )
        return nb._neff_path(nb._envs.get_neff_cache_dir(nb.BACKEND_NAME), pk), None

    orig_executor_for = nb._executor_for
    # cache_key -> (weak ref to the restored artifact the kept Executor was built for, its NEFF path)
    owners: dict = {}

    def executor_for(artifact):
        """Rebuild a kept Executor when a new restored artifact names another NEFF.

        Lite keeps one Executor per cache_key. After a graph swap the restored
        artifact for a cache_key is a new object, possibly naming another NEFF
        (same graph, other compiler arguments). Only then is the kept Executor
        dropped, which also lets the runtime unload the old NEFF. The identity
        check keeps the per-step cost at one dict lookup.
        """
        key = artifact.cache_key
        if not getattr(artifact, "restored", False):
            return orig_executor_for(artifact)
        owner = owners.get(key)
        if owner is not None and owner[0]() is artifact:
            return orig_executor_for(artifact)
        path = resolve_neff(artifact)[0]
        if owner is not None and owner[1] != path:
            with nb._EXECUTORS_LOCK:
                nb._EXECUTORS.pop(key, None)
                nb._EXECUTE_METADATA.pop(key, None)
        owners[key] = (weakref.ref(artifact), path)
        return orig_executor_for(artifact)

    nb._fw_compiler = fw_compiler
    nb._record_persistent_key = record_persistent_key
    nb._resolve_neff = resolve_neff
    nb._executor_for = executor_for
    _applied = True
    logger.debug("neff-args index: installed")
