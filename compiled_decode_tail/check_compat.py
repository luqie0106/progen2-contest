"""Check that both entries use the installed-combination metadata observer."""
import sys
from types import ModuleType
from unittest.mock import patch

from compiled_decode_tail.compat import installed_metadata


class InstalledCombination:
    @property
    def metadata(self):
        return {'kv_cache_optimization': False, 'installed': self.marker}


class GraphSolution(InstalledCombination):
    marker = 'same instance'

    @property
    def metadata(self):
        return {'kv_cache_optimization': True}


module = ModuleType('mlp_block_dispatch.solution')
module.Solution = InstalledCombination
with patch.dict(sys.modules, {'mlp_block_dispatch.solution': module}):
    for side in ('A', 'C'):
        assert installed_metadata(GraphSolution(), side) == {
            'kv_cache_optimization': False, 'installed': 'same instance'}
print('Installed-combination metadata adapter: PASS')
