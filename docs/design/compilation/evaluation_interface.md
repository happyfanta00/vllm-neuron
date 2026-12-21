---
myst:
  html_meta:
    description: "The interface an evaluation system uses to build on CPU machines and measure on Neuron devices"
    content_type: "reference"
    date-modified: "2026-12-21"
---

# Evaluation Interface

An evaluation system builds a model on CPU machines (trace, compile, save the
precompile packages) and measures it on Neuron devices, where nothing may be
traced or compiled again. This page lists what the engine provides for that.
The switches are off by default, and with all of them off the engine behaves
as it does without this interface.

The file `vllm_neuron/evaluation_interface.json` declares the interface of a
given commit:

```json
{
  "interface": 1,
  "features": ["cpu_compile", "package_by_rank", "no_compile",
               "prepare_marker", "resident_swap", "prepare_rank"],
  "validated_with": {"vllm": "...", "torch": "...", "libtorch-neuronx-lite": "...",
                     "neuronx-cc": "...", "nki": "..."}
}
```

- `interface` grows by 1 with each incompatible change to anything on this page.
- `features` names the sections below that the commit implements.
- `validated_with` holds the installed versions (`importlib.metadata.version`)
  of the packages the commit was validated with. The interface patches
  internal functions of `libtorch-neuronx-lite` and relies on messages of
  `torch` and `libtorch-neuronx-lite`, so it holds for these versions only.

## Features

### `cpu_compile`

`VLLM_NEURON_CPU_COMPILE=1`, `VLLM_NEURON_CPU_COMPILE_PLACEHOLDER_DEVICE=1` and
`NEURON_PLATFORM_TARGET_OVERRIDE=<target>` trace, compile and save the
precompile packages on a machine with no Neuron device. See
[CPU compilation](cpu_compilation.md).

### `package_by_rank`

`VLLM_NEURON_PRECOMPILE_DIR_BY_RANK=1` names the package directory of a rank
after the rank and not after the NeuronCores it runs on:

```text
$VLLM_CACHE_ROOT/neuron/torch_compile/<fingerprint>/dp_<i>/rank_<k>/dynamo/topo_<digest>/rank_<k>/
```

The fingerprint depends on the configuration and on the code, cache and model
paths. It does not depend on the machine or on the value of
`NEURON_VISIBLE_DEVICES`. A build and its measurement must both set the switch.
Two servers that share a cache root and a fingerprint need separate package
directories.

### `no_compile`

`VLLM_NEURON_NO_COMPILE=1` makes a graph that would be traced or compiled an
error, at startup and in a resident swap. There is no fallback. The error
message starts with

```text
VLLM_NEURON_NO_COMPILE=1: rank <k> would trace a graph with inputs [...]
VLLM_NEURON_NO_COMPILE=1: rank <k> would compile a graph with inputs [...]
```

These four strings in the server log mean that a build artifact is missing or
does not match. They are part of the interface:

| String | Meaning | Raised by |
| --- | --- | --- |
| `VLLM_NEURON_NO_COMPILE=1: rank` | A graph is not covered by the package, or its guards did not pass | vLLM Neuron |
| `No NEFF recorded for cache_key` | The NEFF index has no entry for a restored graph and its compiler arguments | vLLM Neuron |
| `is neither on disk at` | The NEFF of a restored graph is not in the NEFF cache | `libtorch-neuronx-lite` |
| `Source code changes detected for` | A traced source file differs from the one the package was built from | `torch` |

When a rank fails while it extracts or restores its graphs, every rank of the
TP group stops with an error (the other ranks raise `PeerRankFailedError`), the
engine core stops, and `vllm serve` exits with a non-zero code.

### `prepare_marker`

With `VLLM_NEURON_PREPARE_DONE_DIR=<dir>`, each rank writes
`<dir>/rank_<k>.json` after it has saved its precompile package (written to a
temporary file and renamed). Fields:

| Field | Content |
| --- | --- |
| `rank` | The TP rank |
| `package_dir` | The package directory of the rank |
| `compilation_s` | Seconds from the start of graph extraction to the package save |
| `time` | Unix time of the marker |
| `trace_jobs` | Number of jobs in the trace pool of the rank |
| `lanes` | Number of lanes the pool ran |
| `trace_s` | Wall time of the pool in seconds |

The last three are absent when the trace pool did not run. Both build modes
write the marker.

### `resident_swap`

With `VLLM_SERVER_DEV_MODE=1`, `POST /collective_rpc` with method
`hot_reload_graphs` and the argument `package_dir` replaces every compiled
graph of a running server with the graphs of another package. Each rank
returns `total_s`, `device_mem_after` and `guard_finalizers_detached`, among
other fields. `POST /reset_prefix_cache` drops the prefix cache. The caller
puts the new model code at the code path of the server before the swap.

With `no_compile`, a package that lacks a graph is an error, with the same
message as at startup. When any rank fails in a swap, every rank raises (the
other ranks raise `PeerRankFailedError`) and the request returns HTTP 500. The
server keeps running, but restart it before the next swap: its graphs are half
swapped, and the executor stops reading at the first failed reply, so the
replies of the other ranks would answer the next request.

A rank that lacks one of the prefill or decode graphs fails while the other
ranks run that graph on the device. Those ranks then fail with a device timeout
(30 seconds) before the request returns; the missing graph is named in the log
of the rank that lacks it.

### `prepare_rank`

`python -m vllm_neuron.vllm.prepare_rank --rank K <arguments of vllm serve>`
builds one rank in one process. See
[Building one rank at a time](cpu_compilation.md#building-one-rank-at-a-time).

- The process talks to no other rank and listens on no TCP port.
- It empties the package directory of rank K, then builds the package.
- Exit code 0: the package is saved. 1: trace or compile error. 2: usage error.
- It writes the `prepare_marker`.
- Runs for K = 0..N-1 may start in any order and at the same time. On one NEFF
  cache directory, each graph is compiled once.
- N is the `--tensor-parallel-size` of the arguments.

Validated on: Qwen3.5-27B (`contrib/models/qwen3_5`) at TP8 on two Neuron
devices, with the screening bucket set (prefill 2048 and 8192, decode 8192,
65536 and 131072) and the full bucket set (decode 4096, 8192, 16384, 65536 and
131072, plus the fallback graph). Other models and TP degrees are not
validated.

## Trace lanes

`NEURON_LIBTORCH_PARALLEL_TRACE_WORKERS=L` sets the lanes of the trace pool in
both build modes. The engine raises a lower value to the number of cache
page-copy job groups, and to 2 at least, and logs a warning. The reason is in
`NeuronWorker._min_trace_lanes`: page-copy groups traced in one lane leave a
package with the graphs of only one cache layout. `prepare_rank` refuses the
value 1 (exit code 2).

## Compiler calls

A build calls `neuronx-cc` from `PATH`, one process for each graph, and the
NEFF cache takes a file lock for each graph across processes. Both are the
behavior of `libtorch-neuronx-lite`. The engine does not go around them.
