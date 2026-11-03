"""Load2 batch-efficiency candidate: native out_proj routing on current integration."""
from long_kv_attention.solution import Solution as Control


class Solution(Control):
    team_name = 'load2_outproj_native'

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from mlp_native.runtime import load_native
        from outproj_native.core import install, ROUTES_PROJ
        install(self.model, load_native(), ROUTES_PROJ['out_proj'])

    @property
    def metadata(self):
        return dict(super().metadata, outproj_native_route=True)
