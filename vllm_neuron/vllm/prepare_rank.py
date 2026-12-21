# SPDX-License-Identifier: Apache-2.0
"""Trace and compile ONE rank of a TP engine, in one process, with no other rank.

A CPU-compile build of a TP-N engine normally starts ``vllm serve``: an API
server, an engine core and N workers, which rendezvous and then all trace at
the same time. This entry prepares a single rank instead::

    VLLM_NEURON_CPU_COMPILE=1 VLLM_NEURON_CPU_COMPILE_PLACEHOLDER_DEVICE=1 ... \\
    python -m vllm_neuron.vllm.prepare_rank --rank 3 <the arguments of `vllm serve`>

It runs the same steps as rank 3's worker in the full engine (device and process
groups, model, KV cache, graph extraction, package save) and exits. N runs, one
for each rank, in any order, at any time, on any machines, leave the same NEFFs
and the same per-rank precompile packages as one full CPU-compile engine.

What it needs
-------------

* The environment of the full CPU-compile build, unchanged: ``VLLM_NEURON_CPU_COMPILE=1``,
  the placeholder-device switch, ``NEURON_VISIBLE_DEVICES`` (all N cores, not
  the one of this rank), ``VLLM_CACHE_ROOT``, the model flags, and so on.
* The arguments of ``vllm serve``, unchanged, model path first. The configuration
  is built by vLLM's own ``serve`` parser, so its hash, and with it the package
  directory ``<fingerprint>/dp_0/rank_<k>``, is the one the server computes.
* One replica on one node (no data parallelism, ``nnodes == 1``).

What it does differently from the full engine
---------------------------------------------

* Process groups have no peers (``vllm_neuron.parallel.peerless``).
* The worker runs in this process. There is no API server, no engine-core
  process and no worker for any other rank.
* The compilation service belongs to this process
  (``NEURON_COMPILE_SERVICE_SOCKET`` defaults to a per-process path), because a
  service shared between rank processes would stop when its owner exits. Two
  rank processes that reach the same uncompiled graph at the same time may both
  compile it; the NEFF cache makes any later request a hit.

Result
------

The package directory of this rank is emptied first: a CPU-compile process
cannot restore a package, so a package from an earlier run is replaced. The
directories of the other ranks are not touched.

Exit code 0 after the package of this rank is saved. With
``VLLM_NEURON_PREPARE_DONE_DIR`` set, the worker also writes ``rank_<k>.json``
there, as in the full build. Any failure is a non-zero exit code with the
traceback in the log.

The number of trace lanes is ``NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS``, capped
at the number of graphs. Unset, it is the number of CPUs this process may run
on (its affinity mask), because those CPUs serve this rank alone, and at least
2. Each lane is one process that traces one graph at a time on about one CPU.
A value of 1 is refused (exit code 2): a package traced on a single lane does
not cover every graph when a server restores it.
"""

from __future__ import annotations

import argparse
import functools
import logging
import os
import shutil
import sys
import time

logger = logging.getLogger(__name__)

_PROG = "python -m vllm_neuron.vllm.prepare_rank"
_LANES_ENV = "NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS"
# One lane traces every graph in one process, and the package it leaves misses
# a page-copy graph at restore. Measured on the full engine as well as here.
_MIN_LANES = 2


def _split_argv(argv: list[str]) -> tuple[int, list[str]]:
    """Return (rank, arguments for vLLM's ``serve`` parser)."""
    parser = argparse.ArgumentParser(
        prog=_PROG,
        allow_abbrev=False,
        description="Trace and compile one rank of a TP engine (CPU-compile build).",
        usage=f"{_PROG} --rank K <arguments of `vllm serve`>",
    )
    parser.add_argument(
        "--rank", type=int, required=True, help="The TP rank to prepare, 0-based."
    )
    own, rest = parser.parse_known_args(argv)
    if rest[:1] == ["--"]:
        rest = rest[1:]
    if rest[:1] == ["serve"]:
        rest = rest[1:]
    if not rest:
        parser.error("the arguments of `vllm serve` are missing")
    return own.rank, rest


def _build_vllm_config(serve_argv: list[str]):
    """Build the engine configuration exactly as ``vllm serve`` does.

    Same parser, same validation and same ``create_engine_config`` call as the
    API server (``vllm.entrypoints.cli.main`` and ``build_async_engine_client``).
    The package fingerprint covers the configuration hash, so a configuration
    built another way would save the package where the server does not look.
    """
    import vllm.entrypoints.cli.serve as serve_cli
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.launchers.cli_args import propagate_flash_late_interaction
    from vllm.entrypoints.serve.utils.api_utils import cli_env_setup
    from vllm.logger import configure_logging_from_args
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    cli_env_setup()
    parser = FlexibleArgumentParser(description="vLLM CLI")
    subparsers = parser.add_subparsers(required=False, dest="subparser")
    cmd = serve_cli.cmd_init()[0]
    cmd.subparser_init(subparsers)
    args = parser.parse_args(["serve", *serve_argv])
    configure_logging_from_args(args)
    cmd.validate(args)
    if getattr(args, "model_tag", None) is not None:
        args.model = args.model_tag

    engine_args = AsyncEngineArgs.from_cli_args(args)
    propagate_flash_late_interaction(args, engine_args)
    return engine_args.create_engine_config(
        usage_context=UsageContext.OPENAI_API_SERVER
    )


def _executor_class(rank: int):
    """Return an in-process executor whose only worker is ``rank``."""
    from multiprocessing import Lock

    from vllm.platforms import current_platform
    from vllm.v1.executor.uniproc_executor import UniProcExecutor
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    class SingleRankExecutor(UniProcExecutor):
        """``UniProcExecutor`` with the rank arguments of a multiproc worker."""

        def _init_executor(self) -> None:
            # The wrapper's ranks index the per-worker lists of this executor
            # (init kwargs, KV cache configs), which have one element. The TP
            # rank reaches the worker through the kwargs below.
            self.driver_worker = WorkerWrapperBase(rpc_rank=0)
            distributed_init_method, _, _ = self._distributed_args()
            kwargs = dict(
                vllm_config=self.vllm_config,
                local_rank=rank,
                rank=rank,
                distributed_init_method=distributed_init_method,
                # As MultiprocExecutor._is_driver_worker.
                is_driver_worker=rank % self.parallel_config.tensor_parallel_size == 0,
                shared_worker_lock=Lock(),
            )
            self.driver_worker.init_worker(all_kwargs=[kwargs])
            self.driver_worker.init_device()
            self.driver_worker.load_model()
            current_platform.update_block_size_for_backend(self.vllm_config)

    return SingleRankExecutor


def _start_from_empty_package_dir() -> None:
    """Remove a package this rank left earlier, before the worker's first compile.

    A CPU-compile process cannot restore a package: the restore loads each NEFF
    onto a device, and the process stops with "Could not load the model". So a
    build of this rank replaces what is there. Only the directory of this rank
    is touched; the other ranks of the build may be writing theirs.
    """
    from vllm_neuron.vllm import inductor_cache

    configure = inductor_cache.configure_torchinductor_cache_dir

    @functools.wraps(configure)
    def configure_and_clear(*args, **kwargs):
        cache_dir = configure(*args, **kwargs)
        stale = sorted(os.listdir(cache_dir))
        for name in stale:
            path = os.path.join(cache_dir, name)
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.unlink(path)
        if stale:
            logger.warning(
                "Removed the existing precompile package of this rank (%s in %s). "
                "This build replaces it.",
                ", ".join(stale),
                cache_dir,
            )
        return cache_dir

    # The worker looks the function up in the module when it loads the model.
    inductor_cache.configure_torchinductor_cache_dir = configure_and_clear


def _drop_exit_save() -> None:
    """Leave nothing for the package save that Lite registers at interpreter exit.

    The worker saved the package when the last graph was traced. The exit-time
    save would write the same entries again, and after shutdown has destroyed
    the process groups it writes them to another directory (``topo_none``), which
    doubles the package. Clear the recorded entries so that save has no work.
    """
    try:
        from torch._dynamo.precompile_context import PrecompileContext

        PrecompileContext.clear()
    except Exception:  # noqa: BLE001 - the package is already saved
        logger.warning("Could not clear the precompile context.", exc_info=True)


def main(argv: list[str] | None = None) -> int:
    """Prepare one rank. Returns the process exit code."""
    rank, serve_argv = _split_argv(sys.argv[1:] if argv is None else argv)

    from vllm_neuron import envs

    if not envs.VLLM_NEURON_CPU_COMPILE:
        print(
            f"{_PROG}: VLLM_NEURON_CPU_COMPILE=1 is required. This entry only "
            "builds; a device server needs every rank.",
            file=sys.stderr,
        )
        return 2

    # The CPUs of this process serve one rank. Lite's default divides them by
    # the ranks of the node, which fits a full engine where every rank forks a
    # pool, and would leave a rank process on a few CPUs with a single lane.
    os.environ.setdefault(
        _LANES_ENV, str(max(_MIN_LANES, len(os.sched_getaffinity(0))))
    )
    if os.environ[_LANES_ENV].strip() == "1":
        print(
            f"{_PROG}: {_LANES_ENV}=1 is not supported. A package traced on one "
            "lane does not cover every graph when a server restores it (also "
            f"true for `vllm serve`). Use {_MIN_LANES} or more, or leave it unset.",
            file=sys.stderr,
        )
        return 2

    t0 = time.perf_counter()
    vllm_config = _build_vllm_config(serve_argv)
    parallel_config = vllm_config.parallel_config
    if parallel_config.nnodes != 1 or parallel_config.data_parallel_size != 1:
        print(
            f"{_PROG}: one replica on one node only (nnodes="
            f"{parallel_config.nnodes}, data_parallel_size="
            f"{parallel_config.data_parallel_size}).",
            file=sys.stderr,
        )
        return 2
    world_size = parallel_config.world_size
    if not 0 <= rank < world_size:
        print(
            f"{_PROG}: --rank {rank} is outside 0..{world_size - 1}.", file=sys.stderr
        )
        return 2

    from vllm_neuron.parallel import peerless

    peerless.enable(rank)
    # One compilation service for each rank process. The worker's default names
    # the socket after the parent pid, which rank processes started by one
    # launcher share; the rank that owns the service can exit first.
    os.environ.setdefault(
        "NEURON_COMPILE_SERVICE_SOCKET",
        f"/tmp/neuron_compile_service_{os.getuid()}_rank{rank}_{os.getpid()}.sock",
    )

    _start_from_empty_package_dir()

    from vllm.v1.engine.core import EngineCore
    from vllm.v1.utils import set_process_title

    set_process_title(f"PrepareRank_TP{rank}")
    logger.info("Preparing rank %d of %d in this process.", rank, world_size)

    # vLLM's own engine core drives the worker: KV cache specs and sizing,
    # initialize_from_config, then compile_or_warm_up_model, where the worker
    # traces, saves its package and writes the prepare-done marker.
    core = EngineCore(vllm_config, _executor_class(rank), log_stats=False)

    _drop_exit_save()
    logger.info(
        "Prepared rank %d of %d in %.1f s (package directory %s).",
        rank,
        world_size,
        time.perf_counter() - t0,
        os.environ.get("TORCHINDUCTOR_CACHE_DIR", "?"),
    )
    try:
        core.shutdown()
    except Exception:  # noqa: BLE001 - the build artifacts are complete
        logger.warning("Engine core shutdown raised.", exc_info=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
