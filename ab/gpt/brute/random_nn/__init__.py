"""Random network generator.

The package builds a typed operation graph, probes candidate nodes against
PyTorch, renders a plain ``nn.Module``, and records every failure without
removing an operation from the catalog.
"""

from .registry import OperationRegistry, load_registry
from .graph import Graph
from .builder import Builder, BuildResult

__all__ = [
    "OperationRegistry",
    "load_registry",
    "Graph",
    "Builder",
    "BuildResult",
]
