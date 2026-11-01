"""Explicit opt-in decode-only experiment, unchanged inherited generation."""
import os
from qkv_fp32_optimized.solution import Solution as Control


class Solution(Control):
    team_name = 'mlp_native_decode_only'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.native_routes = {}
        enabled = os.environ.get('PROGEN_MLP_NATIVE_DECODE_ONLY', '0')
        if enabled not in ('0', '1'):
            raise ValueError('PROGEN_MLP_NATIVE_DECODE_ONLY must be 0 or 1')
        if enabled == '1':
            from mlp_native.runtime import load_native
            from mlp_native_decode_only.core import install
            self.native_routes = install(self.model, load_native())
            destination = os.environ.get('PROGEN_MLP_NATIVE_ROUTE_FILE')
            if destination:
                import atexit
                import json
                from pathlib import Path
                from mlp_native_decode_only.core import routing_rows
                def save_routes():
                    Path(destination).write_text(json.dumps(routing_rows(self.native_routes), indent=2)+'\n')
                atexit.register(save_routes)
