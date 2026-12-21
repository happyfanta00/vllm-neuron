# SPDX-License-Identifier: Apache-2.0
"""Process groups without peers, for a build that traces one rank per process.

A CPU-compile build only traces and compiles. No collective runs: the trace
lowers each collective into the graph from the group's declared replica mesh
and from this rank's index in the group, and both come from the configuration.
The other ranks are needed only by the way the groups are created:

  * ``dist.init_process_group`` and ``dist.new_group`` on Gloo rendezvous with
    every member of the group.
  * vLLM's TP group owns a shared-memory ``MessageQueue``. Rank 0 writes and the
    other ranks read. Creation broadcasts the handle over Gloo, and the writer
    then waits for every reader.
  * ``tp_barrier`` and ``world_barrier`` wait for every rank.

With this mode on, a process creates every group on torch's ``fake`` backend,
which keeps the rank and the size of a group and talks to no one. The barriers
return at once, and the ``MessageQueue`` of this rank attaches to a writer that
lives in this process. The group objects have the same Python type, the same
names and the same replica meshes as on Gloo, so the graphs and the precompile
package are the ones a full engine produces for this rank.

Only ``vllm_neuron.vllm.prepare_rank`` turns this on. A process in this mode
cannot serve: a collective on a ``fake`` group does nothing.
"""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)

# The rank this process prepares, or None when the mode is off. Module state and
# not an environment variable: the parallel-trace lanes are forks and inherit it.
_RANK: int | None = None

# Writers that exist only so a reader rank has a queue to attach to.
_KEEPALIVE: list = []


def enabled() -> bool:
    """Return True when this process creates its process groups without peers."""
    return _RANK is not None


def rank() -> int | None:
    """Return the rank this process prepares, or None when the mode is off."""
    return _RANK


def enable(rank: int) -> None:
    """Turn the mode on for ``rank``. Call before the worker initializes.

    Raises:
        RuntimeError: outside CPU-compile mode, or when a process group exists.
    """
    global _RANK
    import torch.distributed as dist

    from vllm_neuron import envs

    if not envs.VLLM_NEURON_CPU_COMPILE:
        raise RuntimeError(
            "Peerless process groups are for CPU-compile builds only "
            "(VLLM_NEURON_CPU_COMPILE=1). A device server needs every rank."
        )
    if dist.is_initialized():
        raise RuntimeError(
            "Peerless process groups must be enabled before the first process group."
        )
    _RANK = int(rank)


def install() -> None:
    """Route group creation to the ``fake`` backend. Idempotent.

    ``init_neuron_distributed_environment`` calls this after the replica-mesh
    patches, so the mesh wrapper of ``dist.new_group`` stays underneath and
    still records each group's mesh.
    """
    if not enabled():
        return
    import torch.distributed as dist

    if getattr(dist.init_process_group, "_neuron_peerless", False):
        return

    orig_init, orig_new = dist.init_process_group, dist.new_group

    @functools.wraps(orig_init)
    def init_process_group(*args, **kwargs):
        if kwargs.get("rank", _RANK) != _RANK:
            raise RuntimeError(
                f"This process prepares rank {_RANK}, but a process group for "
                f"rank {kwargs.get('rank')} was requested."
            )
        # No store and no init method: torch gives the fake backend its own store.
        kwargs.update(backend="fake", store=None, init_method=None)
        kwargs.pop("timeout", None)  # the fake backend has no timeout
        return orig_init(*args, **kwargs)

    @functools.wraps(orig_new)
    def new_group(*args, **kwargs):
        kwargs["backend"] = "fake"
        kwargs.pop("timeout", None)
        return orig_new(*args, **kwargs)

    init_process_group._neuron_peerless = True
    dist.init_process_group = init_process_group
    dist.new_group = new_group

    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    def create_from_process_group(
        pg,
        max_chunk_bytes,
        max_chunks,
        writer_rank=0,
        external_writer_handle=None,
        blocking=True,
    ):
        """Build this rank's end of the group queue with no other rank present."""
        if external_writer_handle is not None:
            raise RuntimeError(
                "An external MessageQueue writer is not supported without peers."
            )
        from vllm.distributed.parallel_state import in_the_same_node_as

        group_rank = dist.get_rank(pg)
        group_world_size = dist.get_world_size(pg)
        status = in_the_same_node_as(pg, source_rank=writer_rank)
        same_node_ranks = [i for i, s in enumerate(status) if s]
        # The writer exactly as vLLM builds it on the writer rank.
        writer = MessageQueue(
            n_reader=group_world_size - 1,
            n_local_reader=len(same_node_ranks) - 1,
            local_reader_ranks=[i for i in same_node_ranks if i != writer_rank],
            max_chunk_bytes=max_chunk_bytes,
            max_chunks=max_chunks,
        )
        if group_rank == writer_rank:
            return writer
        # A reader rank: the same reader object as in a full engine, attached to
        # a writer in this process. No one writes to it and no one waits for it.
        _KEEPALIVE.append(writer)
        return MessageQueue.create_from_handle(writer.export_handle(), group_rank)

    MessageQueue.create_from_process_group = staticmethod(create_from_process_group)
    logger.info(
        "Peerless process groups: rank %d creates its groups on the fake backend.",
        _RANK,
    )
