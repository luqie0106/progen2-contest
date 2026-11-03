"""Experimental entry: caller must explicitly warm compilation before timing."""
from attention_cap288.solution import Solution as Control
from full_prefill_compile.candidate import install

class Solution(Control):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefill_experiment = install(self.blocks)
