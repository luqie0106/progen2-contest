"""CPU checks of actual inheritance, scoped binding, graph reuse and gates."""
import copy
import importlib.util
from pathlib import Path
import sys
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'tools')]


def main():
    if importlib.util.find_spec('triton') is None:
        triton = types.ModuleType('triton'); tl = types.ModuleType('triton.language')
        triton.jit = lambda fn:fn; tl.constexpr = object(); triton.language = tl
        sys.modules.update({'triton':triton,'triton.language':tl})
    from fc_out_integration.solution import Solution
    from submission.solution import Solution as Default
    from load14_load23_scoped.solution import Solution as Integration
    from fc_out_full.fc_callable import FixedFCOut
    from load14_multi_token_attention.solution import route
    assert Solution.__mro__[1] is Integration
    assert Default is Solution
    assert route(1,256) == route(4,64) == 'multi-k16'
    assert route(8,256) == route(4,512) == 'single-graph'
    assert Solution._verify is Integration._verify
    assert Solution._verify_rows is Integration._verify_rows
    assert Solution._joined_projection is Integration._joined_projection
    spec = importlib.util.spec_from_file_location('cpu_fc_integration_alias',ROOT/'fc_out_integration/solution.py')
    alias = importlib.util.module_from_spec(spec); spec.loader.exec_module(alias)
    assert alias.FixedFCOut is FixedFCOut
    modules = [types.SimpleNamespace(weight=object(),bias=object()) for _ in range(27)]
    native = tuple(object() for _ in modules)
    def allocate(self,batch,capacity):
        if getattr(self,'_key',None) != (batch,capacity):self._graph = None
        self._key = (batch,capacity)
    def setup(self):
        self.blocks = [types.SimpleNamespace(mlp=types.SimpleNamespace(fc_out=m)) for m in modules]
        self._joined_parts = [dict(fc_out=f) for f in native]
        self._allocate(1,288) # Actual super constructor calls this before fixed bindings exist.
    def generate(self,prefixes,count):
        if (len(prefixes),count) != (4,64):self._allocate(len(prefixes),len(prefixes[0])+count)
        return ['delegated']
    with patch.object(Integration,'__init__',setup), patch.object(Integration,'_allocate',allocate), patch.object(Integration,'generate',generate):
        obj = Solution()
        assert obj._original_fc_out == native and not obj._fc_out_enabled
        assert all(b.mlp.fc_out is m and f.weight is m.weight and f.bias is m.bias
                   for b,m,f in zip(obj.blocks,modules,obj._fixed_fc_out))
        for batch,length,count in ((8,32,256),(8,33,255),(8,32,256),(4,32,512),
                                   (4,512,32),(4,32,512),(4,512,64),(1,32,256),
                                   (4,32,544),(8,64,224),(8,32,256),(8,32,256)):
            active = (batch,length,count) in ((8,32,256),(4,32,512))
            old_active = obj._fc_out_enabled; old_key = obj._key
            graph = object(); obj._graph = graph
            assert obj.generate(['X'*length]*batch,count) == ['delegated']
            assert obj._fc_out_enabled == active
            assert all(p['fc_out'] is f for p,f in zip(obj._joined_parts,obj._fixed_fc_out if active else native))
            invalidated = old_active != active or (old_key != (batch,length+count) and (batch,count)!=(4,64))
            assert (obj._graph is None) == invalidated
        assert all(b.mlp.fc_out is m for b,m in zip(obj.blocks,modules))
    from fc_out_integration.policy import LOADS,ORDER,summarize
    def samples():
        return {name:{s:[1. if s.startswith('A') else (.9 if i in (1,2) else 1.)]*5 for s in ORDER}
                for i,name in enumerate(LOADS)}
    good = samples(); assert summarize(good)['comparison']['passed']
    bad = copy.deepcopy(good); bad[LOADS[0]]['B1'] = [1.01226]*5; bad[LOADS[0]]['B2'] = [.98]*5
    assert not summarize(bad)['comparison']['passed'], 'Mean concealed Load1 failed mirror'
    bad = copy.deepcopy(good); bad[LOADS[3]]['B2'] = [1.011]*5
    assert not summarize(bad)['comparison']['passed'], 'Load4 mirror limit removed'
    bad = copy.deepcopy(good); bad[LOADS[2]]['B1'] = bad[LOADS[2]]['B2'] = [.999]*5
    assert not summarize(bad)['comparison']['passed'], 'Insufficient Load3 benefit'
    bad = copy.deepcopy(good); bad[LOADS[1]]['A1'][0] = .85
    assert not summarize(bad)['comparison']['passed'], 'Strict sample separation removed'
    from fc_out_integration.run import runtime_identity,committed_hashes
    import fc_out_integration.run as runner
    pre = runner.read(ROOT/'fc_out_full/prerequisite.json')
    assert committed_hashes('HEAD',['fc_out_splitk4/kernel.py'])['fc_out_splitk4/kernel.py'] == pre['kernel_source_sha256']
    accepted = pre['runtime_identity']
    runtime = {k:v for k,v in accepted['runtime'].items() if k!='native'}
    runtime.update(native_sha256=accepted['extension_sha256'],triton_version='test')
    files = {'runtime.json':runtime, **{name:copy.deepcopy(accepted['environment']) for name in
             ('environment-before.json','environment-after.json','extended-environment-after.json')}}
    files['environment-before.json']['loaded_libraries'] = [] # Native loads after the initial snapshot.
    with patch.object(runner,'read',side_effect=lambda p:files[p.name]):
        runtime_identity(Path('mock-worker'),pre)
        files['extended-environment-after.json']['precision']['allow_tf32'] = True
        try:runtime_identity(Path('mock-worker'),pre)
        except ValueError:pass
        else:raise AssertionError('Extended numeric checks changed precision undetected')
    from fc_out_full.check import main as old_checks
    # That check supplies the same Triton fallback on machines without Triton.
    if getattr(sys.modules.get('triton'),'__spec__',True) is None:
        sys.modules['triton'].__spec__ = importlib.util.spec_from_loader('triton',loader=None)
    old_checks()
    print('CURRENT_INTEGRATION_CPU_CHECK_PASS (no DCU execution)')


if __name__=='__main__':main()
