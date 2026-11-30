"""In-kernel tensor-parallel all-reduce of a decode block output (validation step 1).

The fused DeltaNet + MLP decode kernel (docs/fused_deltanet_mlp_kernel_plan.md in
vllm-neuron-opt) has to all-reduce inside the kernel, so that one kernel can span the
block boundary and keep streaming the next block's weights during the collective. This
module is the smallest kernel that does that on this stack (trn2, LNC=2, TP=4): it
replaces the compiler's all-reduce of the DeltaNet block output, and nothing else.

At LNC=2 a logical rank is two NeuronCores. Following
``nkilib.core.attention.attention_kv_parallel_segmented_cte``, the collective operands
live in ``shared_hbm``: each core copies its half of the columns into the shared source,
one collective runs over the TP group, and each core copies its half of the sum back.
Collectives cannot read or write the kernel's I/O tensors directly.

The sum is bf16, as the compiler's all-reduce of the bf16 block output.
"""

import torch

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nki.collectives import ReplicaGroup

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki


@nki.jit
def _all_reduce_kernel(x, replica_groups: tuple):
    """``out = all_reduce(x)`` over the ranks ``replica_groups``; x [B, H] @ HBM."""
    shard = nl.program_id(0)
    n_cores = nl.num_programs(0)
    B, H = x.shape
    Hc = H // n_cores
    c0 = shard * Hc
    rg = ReplicaGroup([list(replica_groups)])

    buf = nl.private_hbm if n_cores == 1 else nl.shared_hbm
    src = nl.ndarray((B, H), dtype=x.dtype, buffer=buf, name="ar_src")
    dst = nl.ndarray((B, H), dtype=x.dtype, buffer=buf, name="ar_dst")
    nisa.dma_copy(dst=src[0:B, c0 : c0 + Hc], src=x[0:B, c0 : c0 + Hc])
    ncc.all_reduce(dsts=[dst], srcs=[src], op=nl.add, replica_group=rg)
    out = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out[0:B, c0 : c0 + Hc], src=dst[0:B, c0 : c0 + Hc])
    return out


_wrapped = wrap_nki(_all_reduce_kernel)


def kernel_all_reduce(x: torch.Tensor, ranks: tuple, lnc: int = 2) -> torch.Tensor:
    """Return the all-reduce of ``x`` [B, H] over ``ranks``, from one NKI kernel."""
    return _wrapped[lnc](x=x, replica_groups=ranks)
