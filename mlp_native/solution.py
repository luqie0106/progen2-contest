"""Experimental entry, available only with a passed, source-bound Gate 2 plan."""
import json
import os
from pathlib import Path
from qkv_fp32_optimized.solution import Solution as IntegratedSolution


class Solution(IntegratedSolution):
    def __init__(self, *args, **kwargs):
        from mlp_native.runtime import install, load_native
        from tools.mlp_native_common import verify_gate
        session = Path(os.environ['MLP_NATIVE_SESSION']).resolve()
        gate = verify_gate(session)
        super().__init__(*args, **kwargs)
        install(self.model, gate['plan'], load_native())
        self.native_mlp_plan = gate['plan']

    @property
    def metadata(self):
        return dict(super().metadata, native_mlp_plan=getattr(self,'native_mlp_plan',None))
