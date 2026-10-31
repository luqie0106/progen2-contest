"""MLP-only experimental candidates using the existing generation/test interface."""
import os


from baseline.solution import Solution as Baseline
from torch_compile.core import Session, Settings, install


class Solution(Baseline):
    team_name = 'mlp_fusion_experiment'

    def __init__(self, model_dir, tokenizer_path, device='cuda:0'):
        self.variant = os.getenv('PROGEN_MLP_VARIANT', 'eager')
        self.mlp_dtype = os.getenv('PROGEN_MLP_DTYPE', 'float32')
        if self.variant not in ('eager', 'custom-gelu', 'compile-gelu', 'compile-mlp'):
            raise ValueError(f'Unknown MLP variant: {self.variant}')
        if self.mlp_dtype != 'float32':
            raise ValueError('This experiment requires FP32')
        super().__init__(model_dir, tokenizer_path, device)
        self.compile_session = None
        modules = [m for m in self.model.modules() if type(m).__name__ == 'ProGenMLP']
        if not modules:
            raise ValueError('No ProGenMLP found')
        if self.variant.startswith('compile-'):
            self.compile_session = Session(
                Settings(self.variant, os.getenv('PROGEN_COMPILE_MODE', 'default'),
                         os.getenv('PROGEN_COMPILE_DYNAMIC', 'auto')),
                os.getenv('PROGEN_COMPILE_REPORT'))
            install(self.model, self.compile_session)
        elif self.variant == 'custom-gelu':
            from mlp_fusion.gelu import FusedNewGELU
            for module in modules:
                module.act = FusedNewGELU(module.act).eval()

    @property
    def metadata(self):
        return dict(super().metadata, mlp_variant=self.variant, mlp_dtype=self.mlp_dtype,
                    precision='fp32',
                    sdpa=False, numerical_acceptance='requires_full_token_validation')
