#!/usr/bin/env python3
"""Dependency-free ownership and offline gate regressions, without HIP execution."""
import copy
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multi_token_verification.parallel import private_group
from tools.multi_token_parallel import check_parallel


def main():
    class LinearPlan:
        def __init__(self, weight, bias, routes, owner=None):
            self.weight, self.bias, self.routes = weight, bias, routes
            self.owner = owner
            self.handle_id = owner.handle_id if owner else id(self)

        def forward(self, value):
            return value

    class Control:
        def _allocate(self, batch, capacity):
            self._key = (batch, capacity)
            self._step = self.step

        def step(self):
            return self

    control = Control()
    projection = SimpleNamespace(weight=object(), bias=object())
    control.model = SimpleNamespace(transformer=object(), lm_head=projection)
    control.blocks = [SimpleNamespace(ln_1=object(), attn=SimpleNamespace(
        out_proj=projection, resid_dropout=object()), mlp=SimpleNamespace(fc_out=projection)) for _ in range(27)]
    control._joined_parts = [dict(fc_out=LinearPlan(projection.weight, projection.bias, {4: 8891}).forward,
                                  act=object(), dropout=object()) for _ in control.blocks]
    control._joined_weights = [object() for _ in control.blocks]
    control._key, control._graph, control._step = (8, 288), object(), control.step
    module = ModuleType('multi_token_verification.solution')
    module.Control = Control
    with patch.dict(sys.modules, {'multi_token_verification.solution': module}):
        workers = [private_group(control, lambda value, *args: value) for _ in range(2)]
    assert control._key == (8, 288) and control._step() is control
    assert len({id(plan) for worker in workers for plan in worker._private_plans}) == 54
    handles = [{plan.handle_id for plan in worker._private_plans} for worker in workers]
    assert all(len(row) == 1 for row in handles) and handles[0].isdisjoint(handles[1])
    for worker in workers:
        assert all(plan.owner is worker._private_plans[0] for plan in worker._private_plans[1:])
        assert worker._step() is worker and worker._key == (4, 288)
        assert worker._joined_weights is control._joined_weights
        assert worker.model is not control.model and worker.model.transformer is control.model.transformer
        for original, private, parts, plan in zip(control.blocks, worker.blocks, worker._joined_parts, worker._private_plans):
            assert private.attn is not original.attn and private.attn.out_proj is not original.attn.out_proj
            assert private.attn.out_proj.weight is original.attn.out_proj.weight
            assert parts['fc_out'].__self__ is plan and plan.routes == {4: 8891}

    def sample(schedule, duration, count=33):
        state = dict(counter=count, position=32 + count - 1, visible=32 + count - 1, kv_fp32=True)
        groups = 1 if schedule == 'batch8' else 2
        return dict(schedule=schedule, count=count, wall_s=duration, device_span_ms=duration * 1000,
                    outputs=['A' * count] * 8, exact=True, tokens_exact=True, state_exact=True,
                    replay_calls=groups * (count - 1),
                    states=[dict(state) for _ in range(groups)])

    probe = dict(group_rows=[list(range(4)), list(range(4, 8))],
        isolation=dict(state_disjoint=True, native_plans_disjoint=True, native_handles_disjoint=True,
                       native_handle_ids=[[1000] * 27, [2000] * 27], original_native_handle_ids=[3000, 4000],
                       graph_pools_disjoint=True,
                       streams_distinct=True, source_modules_unchanged=True, readonly_weights_shared=True,
                       native_plan_count=54, state_pointers=[list(range(60)), list(range(100, 160))],
                       graph_pools=[[0, 1], [0, 2]], stream_ids=[1, 2]),
        compile_options=dict(max_autotune_gemm_backends='TRITON', autotune_fallback_to_aten=False,
                             force_same_precision=True, **{'triton.cudagraphs': False}),
        baseline=dict(exact=True, outputs=['A' * 256] * 8), reference_outputs=['A' * 256] * 8,
        warmups=[sample('serial', .2), sample('parallel', .15)],
        quick_runs=[sample('batch8', .12), sample('serial', .2), sample('parallel', .15)],
        quick_pass=True, alternating=[sample('serial', 2, 256), sample('parallel', 1.5, 256),
                                      sample('parallel', 1.5, 256), sample('serial', 2, 256)],
        probe_decision='PROBE_GAIN', comparison={})
    result = dict(status='completed', decision='INCONCLUSIVE', parallel_probe=probe,
                  precision=dict(parameters_fp32=True, tf32=False, matmul='highest'))
    assert check_parallel(result)['offline_check'] == 'PASS'
    negative = copy.deepcopy(result)
    negative['parallel_probe'].update(quick_pass=False, alternating=[], probe_decision='NO_GAIN')
    negative['parallel_probe']['quick_runs'][2]['wall_s'] = .21
    negative['decision'] = 'NO_GAIN'
    assert check_parallel(negative)['offline_check'] == 'PASS'
    mutations = [
        lambda p: p['isolation']['state_pointers'][1].__setitem__(0, 0),
        lambda p: p['isolation']['graph_pools'].__setitem__(1, [0, 1]),
        lambda p: p['isolation']['native_handle_ids'][1].__setitem__(0, 1000),
        lambda p: p['isolation']['native_handle_ids'][1].__setitem__(0, 3000),
        lambda p: p['isolation']['native_handle_ids'].__setitem__(1, [1000] * 27),
        lambda p: p['compile_options'].__setitem__('autotune_fallback_to_aten', True),
        lambda p: p['alternating'][2]['outputs'].__setitem__(0, 'C' * 256),
        lambda p: p['alternating'][2]['states'][0].__setitem__('position', 32 + 256),
        lambda p: p['alternating'][2]['states'].clear(),
        lambda p: p['alternating'][2].__setitem__('replay_calls', 255),
        lambda p: p['alternating'][2].__setitem__('wall_s', 2.1),
    ]
    for mutate in mutations:
        broken = copy.deepcopy(result)
        mutate(broken['parallel_probe'])
        try:
            check_parallel(broken)
        except AssertionError:
            pass
        else:
            raise AssertionError('Invalid parallel evidence passed its offline gate')
    print('PASS private group/handle ownership, probe promotion and 11 evidence rejection regressions. No HIP validation.')


if __name__ == '__main__':
    main()
