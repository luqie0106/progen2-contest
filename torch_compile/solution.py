"""FP32 baseline API with one explicit, instance-local compile scope."""
import os

from baseline.solution import Solution as Baseline
from torch_compile.core import Session, Settings, install


class Solution(Baseline):
    team_name = 'torch_compile_fp32_experiment'

    def __init__(self, model_dir, tokenizer_path, device='cuda:0'):
        settings = Settings.environment()
        super().__init__(model_dir, tokenizer_path, device)
        self.compile_session = Session(settings, os.getenv('PROGEN_COMPILE_REPORT'))
        self.compile_session.data['device'] = str(self.device)
        install(self.model, self.compile_session)
        print(f'Compile experiment: {self.metadata}', flush=True)

    @property
    def metadata(self):
        return dict(super().metadata, compile_settings=vars(self.compile_session.settings),
                    compiled_targets=self.compile_session.targets,
                    backend='none' if self.compile_session.settings.scope == 'original' else 'inductor',
                    fullgraph=self.compile_session.settings.scope != 'original', sdpa=False)
