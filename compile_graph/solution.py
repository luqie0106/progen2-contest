"""Task #8: compile the fixed-shape decode subgraph, then capture it into the Full-step Graph.

Inherits the cross-module-GEMM integration (Grouped QKV / Joint RoPE / Native MLP /
Full-step Graph) and wraps the decode step with torch.compile. The first call,
which happens inside _capture() warmup (benchmark's untimed warmup), triggers
compilation; measured generate() calls reuse the compiled + captured graph.

PROGEN_COMPILE_GRAPH=original runs the unmodified control path (no compile).
"""
import os
from types import MethodType

from cross_module_gemm.solution import Solution as Control


class Solution(Control):
    team_name = 'compile_graph_specialization_experiment'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        scope = os.getenv('PROGEN_COMPILE_GRAPH', 'compile')
        if scope == 'compile':
            import torch
            # Compile the unbound decode step (avoids per-instance bound-method
            # identity guards), then rebind to this instance.
            fn = self._step.__func__
            compiled = torch.compile(fn, backend='inductor', fullgraph=False, dynamic=False)
            self._step = MethodType(compiled, self)
        elif scope != 'original':
            raise ValueError(f'Unknown PROGEN_COMPILE_GRAPH scope: {scope}')

    @property
    def metadata(self):
        scope = os.getenv('PROGEN_COMPILE_GRAPH', 'compile')
        return dict(super().metadata,
                    compile_graph_scope=scope,
                    compile_graph_backend='inductor' if scope == 'compile' else 'none',
                    compile_graph_fullgraph=False)
