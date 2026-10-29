"""Compose explicit SDPA attention with instance-local MLP compilation."""
import os

from attention_core.solution import Solution as AttentionSolution
from torch_compile.core import Session, Settings, install


class Solution(AttentionSolution):
    team_name = 'sdpa_compile_mlp_fp32_experiment'

    def __init__(self, model_dir, tokenizer_path, device='cuda:0'):
        settings = Settings.environment()
        if settings.scope not in ('original', 'compile-mlp'):
            raise ValueError('SDPA ablation supports original or compile-mlp only')
        # SDPA patches only Attention; compile must never capture that region.
        super().__init__(model_dir, tokenizer_path, device)
        self.compile_session = Session(settings, os.getenv('PROGEN_COMPILE_REPORT'))
        self.compile_session.data['device'] = str(self.device)
        self.compile_session.data['attention_backend'] = self.attention_backend
        self.compile_session.data['qkv_layout'] = self.qkv_layout
        install(self.model, self.compile_session)
        print(f'SDPA + compile experiment: {self.metadata}', flush=True)

    @property
    def metadata(self):
        data = dict(super().metadata, description='SDPA Attention and optional compiled MLP')
        # AttentionSolution prints metadata before compile_session is constructed.
        if hasattr(self, 'compile_session'):
            data.update(compile_settings=vars(self.compile_session.settings),
                        compiled_targets=self.compile_session.targets,
                        compile_backend=('inductor' if self.compile_session.targets else 'none'))
        return data
