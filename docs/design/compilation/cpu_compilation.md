---
myst:
  html_meta:
    description: "Ahead-of-time CPU compilation and NEFF extraction"
    content_type: "conceptual-deep-dive"
    date-modified: "2026-12-21"
---

# CPU Compilation

CPU Compilation (`VLLM_NEURON_CPU_COMPILE=1`) compiles model graphs on a CPU
instance using the `neuron_libtorch_graph_capture` backend but does **not** execute
them. This eliminates the need to use Neuron instances for compilation and
enables scaling compilation across many parallel CPU instances.

Beyond validating that the compilation pipeline succeeds, CPU Compilation can
be used to extract compiled graph artifacts (NEFFs), save them to a remote
cache, and reuse those artifacts for later execution on Neuron devices. This
decouples compilation cost from execution cost and enables workflows where
compilation happens once on CPU infrastructure and the resulting NEFFs
are consumed by multiple Neuron instances without recompilation.

## How It Works

CPU Compile mode exercises the full `torch.compile` path (tracing, FX passes,
graph lowering) without needing a Neuron device. It catches issues in graph
capture, shape specialization, and backend passes that would otherwise only
surface during on-device compilation.

You **cannot** run inference or validate numerical outputs in this mode, it
only confirms that the compilation pipeline completes without error.

## Requirements

- `NEURON_PLATFORM_TARGET_OVERRIDE` is required to specify the target platform
  for compilation, since no hardware is present to auto-detect it. Valid list
  of target values can be found as part of the `--target` flag in the output of `neuronx-cc compile --help` command for the installed version of neuron compiler.
- `VLLM_NEURON_CPU_COMPILE` and `VLLM_NEURON_CPU_MODE` cannot be enabled
  together, they are orthogonal modes. CPU Mode runs inference on CPU; CPU
  Compilation only compiles graphs.

## When to Use

| Use case | Example |
| ---------- | --------- |
| Validating graph capture succeeds for a model | New model bringup on a CPU dev instance |
| Testing FX passes and backend transformations | Verifying custom passes don't break compilation |
| Pre-compiling NEFFs on CPU for later device execution | Compile on CPU instance, save to remote cache, execute on Neuron with cache hits |

## Parallel Compilation Workers

`NEURON_LIBTORCH_PARALLEL_COMPILE_WORKERS` controls the number of parallel
compilation workers. On the XLA backend, it defaults to 8. On the native
backend, `NEURON_COMPILE_SERVICE_WORKERS` has priority. When neither variable
is set, the native backend starts one worker for each 4 host vCPUs (4 to 128).
On instances with more CPU cores and
higher memory, this value can be increased to reduce total compilation time.
Speedups are only realized when the number of graphs to compile exceeds the
worker count — if there are fewer graphs than workers, additional workers
provide no benefit. Even with many graphs, scaling is bounded by available CPU
and memory resources.

## Building One Rank at a Time

A CPU-compile `vllm serve` starts every rank of the engine, and all of them
trace at the same time. `vllm_neuron.vllm.prepare_rank` builds a single rank in
one process, with no API server and no other rank:

```bash
VLLM_NEURON_CPU_COMPILE=1 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 \
python -m vllm_neuron.vllm.prepare_rank --rank 3 <the arguments of `vllm serve`>
```

Use the environment and the arguments of the full CPU-compile build without
change (`NEURON_VISIBLE_DEVICES` still lists the cores of all ranks). The
process traces the graphs of rank 3, compiles the NEFFs that the NEFF cache
does not have, saves the precompile package of rank 3 and exits with code 0.
One run for each rank leaves the same NEFFs and the same per-rank packages as
one full CPU-compile engine, so the runs can be scheduled independently: one
after another on a small machine, all at once on a large one, or on several
machines that share (or later merge) the cache directory.

- **Process groups.** The process creates its `torch.distributed` groups on
  torch's `fake` backend (`vllm_neuron/parallel/peerless.py`). A group keeps its
  rank, size, name and replica mesh, and the trace needs nothing else, because
  collectives are lowered into the graph. Nothing is sent between ranks and no
  port is used.
- **Trace lanes.** `NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS`, capped at the
  number of trace jobs. Unset, it is the number of CPUs in the affinity mask of
  the process, and at least 2. Each lane is a process on about one CPU. The
  value 1 is refused: see [Trace lanes](#trace-lanes).
- **Compilation.** Each rank process has its own compilation service. The NEFF
  cache is locked per graph across processes, so rank processes that run at
  the same time on one cache directory compile each graph once.
- **Package location.** `$VLLM_CACHE_ROOT/neuron/torch_compile/<fingerprint>/dp_0/rank_<k>`,
  as in the full engine. With `VLLM_NEURON_PREPARE_DONE_DIR` set, the worker
  writes `rank_<k>.json` there after the package is saved.
- **Existing package.** A CPU-compile process cannot restore a package (the
  restore loads NEFFs onto a device), so the process empties the directory of
  its rank before the first compile and builds the package again. It does not
  touch the directories of the other ranks. Do not move or delete the whole
  `torch_compile` directory in a launch script while other ranks may be running.
- **Scope.** One replica on one node (`data_parallel_size == 1`,
  `nnodes == 1`), CPU-compile mode only. The process cannot serve.

## Trace Lanes

Each rank forks a pool of trace lanes. A lane is a process that traces its
jobs one after another. `NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS` sets the
number of lanes. Unset, a full engine uses the usable vCPUs divided by the
ranks of the node.

A precompile package traced on one lane is incomplete. The KV cache page-copy
module is compiled once for each cache layout, and torch stores the graphs of
every instance of a function under one package entry, where a later record
replaces an earlier one. Two layouts traced in one process leave the graphs of
one layout. A server that restores such a package traces the other layout
again at startup, or stops when `VLLM_NEURON_NO_COMPILE=1` is set. Layouts
traced in separate lanes are exported one by one and merged.

The engine therefore runs as many lanes as there are page-copy job groups, and
2 at least, when the pool has two jobs or more. It raises a lower value, set or
default, and logs a warning. A TP8 engine on fewer than 16 vCPUs gets 2 lanes
for each rank in place of 1.

## Using Remote Cache for Production Deployments

CPU Compilation integrates with the two-tier compilation cache to enable a
compile-once, deploy-everywhere workflow. Compiled NEFF artifacts are saved
to a remote cache (NFS or FSx mount) during the CPU compile phase and later
consumed by production Neuron instances without any recompilation.

### Workflow

1. **Compile on CPU instance** — Run with `VLLM_NEURON_CPU_COMPILE=1`,
   `NEURON_PLATFORM_TARGET_OVERRIDE` set as the target neuron instance family and
   `NEURON_LIBTORCH_REMOTE_CACHE` pointing to a shared filesystem (NFS/FSx).
   Compiled artifacts are saved to this remote location.

2. **Sync to production** — On production Neuron instances, ensure the remote
   cache artifacts are available on the local filesystem (either via the same
   NFS/FSx mount or by syncing to the local cache directory).

3. **Run on production with no compilation** — The `vllm_neuron` backend
   should not recompile these graphs on production instances. Once the remote
   artifacts are synced with the local cache, all graphs should be cache hits.

### Preventing Compilation on Production Instances

To guarantee that no compilation occurs on production machines, set:

```bash
NEURON_LIBTORCH_DISABLE_GRAPH_CAPTURE_BACKEND=1
VLLM_NEURON_DISABLE_WARMUP_COMPILE=1
```

- `NEURON_LIBTORCH_DISABLE_GRAPH_CAPTURE_BACKEND=1` disables the graph capture
  backend entirely.
- `VLLM_NEURON_DISABLE_WARMUP_COMPILE=1` treats a cache miss as a fatal
  error, raising `RuntimeError` instead of compiling silently. This ensures
  production instances never spend time on unexpected compilation.

Together these flags enforce that production deployments are strictly
cache-hit-only, catching any mismatch between the CPU compile phase and
production execution immediately at startup rather than degrading latency.

## Limitations

- Speculative decoding is not supported with `VLLM_NEURON_CPU_COMPILE` mode.
- With structured outputs and asynchronous scheduling, the sampler graphs do not
  compile in CPU compile mode. The server compiles them at warmup on the Neuron
  instance, one graph for each row count of the forward graphs. See
  [Structured outputs on MRv2](../../guides/features-guide.md#structured-outputs-on-mrv2).
