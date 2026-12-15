# SPDX-License-Identifier: Apache-2.0
"""Keep file paths and line numbers out of the native StableHLO.

The native route keys a NEFF by the SHA-256 of the serialized StableHLO
(``neuron_dynamo_backend/compile.py::_content_key``). The FX importer gives each
op a location built from the FX node's stack trace: an absolute source path and
a line number for every frame. Two consequences follow:

* the same code in another directory (another evaluation slot, another
  worktree) gets a different key for every graph, and compiles every graph
  again;
* an edit that only moves lines (a comment, an added helper) changes the key of
  every graph whose trace passes through that file, so a graph whose
  computation did not change compiles again.

This patch keeps the module hierarchy location (``ClassName[attr][n]/...``),
which names the op without a path or a line, and drops the file locations. The
key then depends on what the graph computes and on the module structure only.
The cost is that profiles and compiler messages no longer map an instruction to
a source line. Set ``VLLM_NEURON_HLO_SOURCE_LOCATIONS=1`` to keep the file
locations, for example while profiling.
"""

import os

_APPLIED = False


def source_locations_enabled() -> bool:
    """Return True when the StableHLO keeps file locations.

    Examples:
        >>> os.environ["VLLM_NEURON_HLO_SOURCE_LOCATIONS"] = "1"
        >>> source_locations_enabled()
        True
    """
    return os.environ.get("VLLM_NEURON_HLO_SOURCE_LOCATIONS", "0") == "1"


def apply_hlo_location_patch() -> bool:
    """Drop file locations from native StableHLO op locations.

    Return True when the patch is installed. A missing native backend (CPU-only
    test images) or an explicit opt-out leaves the importer as it is.

    Examples:
        >>> apply_hlo_location_patch()  # doctest: +SKIP
        True
    """
    global _APPLIED
    if _APPLIED or source_locations_enabled():
        return _APPLIED
    try:
        from libtorch_neuronx_lite._compiler.neuron_dynamo_backend.fx import (
            fx_importer,
        )
        from libtorch_neuronx_lite._compiler.torch_mlir.ir import Location
    except Exception:  # noqa: BLE001 - no native backend in this image
        return False

    cache_cls = fx_importer.NeuronContextCache
    hierarchy_string = fx_importer._get_hierarchy_string

    def get_node_location(self, node):
        hierarchy = hierarchy_string(node)
        if not hierarchy:
            return Location.unknown(context=self._c)
        self.has_hierarchy = True
        return Location.name(hierarchy, context=self._c)

    get_node_location.__doc__ = cache_cls.get_node_location.__doc__
    cache_cls.get_node_location = get_node_location
    _APPLIED = True
    return True
