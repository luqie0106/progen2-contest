"""Compile existing callables only; never replace the model's computation."""
import atexit
from dataclasses import asdict, dataclass
import json
from inspect import ismethod
import os
from pathlib import Path
import subprocess
import time
import traceback
from types import MethodType

import torch

CONFIGS = ('original', 'compile-gelu', 'compile-mlp', 'compile-attention', 'compile-block')


@dataclass(frozen=True)
class Settings:
    scope: str = 'compile-mlp'
    mode: str = 'default'
    dynamic: str = 'auto'

    def __post_init__(self):
        if self.scope not in CONFIGS:
            raise ValueError(f'Unknown compile scope: {self.scope}')
        if self.mode not in ('default', 'reduce-overhead'):
            raise ValueError(f'Unknown compile mode: {self.mode}')
        if self.dynamic not in ('auto', 'true', 'false'):
            raise ValueError(f'Unknown dynamic policy: {self.dynamic}')

    @property
    def dynamic_value(self):
        return {'auto': None, 'true': True, 'false': False}[self.dynamic]

    @classmethod
    def environment(cls):
        return cls(os.getenv('PROGEN_COMPILE_SCOPE', 'compile-mlp'),
                   os.getenv('PROGEN_COMPILE_MODE', 'default'),
                   os.getenv('PROGEN_COMPILE_DYNAMIC', 'auto'))


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def environment():
    root = Path(__file__).resolve().parents[1]
    def git(*args):
        p = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    return dict(torch=torch.__version__, hip=torch.version.hip,
                git_commit=git('rev-parse', 'HEAD'), git_branch=git('branch', '--show-current'),
                git_status=git('status', '--short'),
                cache={k: os.getenv(k) for k in ('TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR', 'TORCH_LOGS')})


class Session:
    """Append compiler events; save full snapshots between calls and at exit."""
    def __init__(self, settings, report=None):
        self.settings = settings
        self.report = Path(report).resolve() if report else None
        self.events = []
        self.targets = []
        self.compiled_functions = {}
        self.call_context = None
        self.data = dict(environment(), recording_schema_version=2, settings=vars(settings), status='configured',
                         targets=self.targets, backend_events=self.events,
                         module_cache_policy='per_instance' if settings.scope in (
                             'compile-mlp', 'compile-attention', 'compile-block') else 'shared_function',
                         fullgraph=settings.scope != 'original', sdpa_pattern_matching=False)
        self.counter_start = {}
        self.metric_ids_start = set()
        self.delegate = None
        if settings.scope != 'original':
            if not callable(getattr(torch, 'compile', None)):
                raise RuntimeError('torch.compile is unavailable')
            import torch._dynamo.config as config
            if config.suppress_errors or config.disable or os.getenv('TORCH_COMPILE_DISABLE') == '1':
                raise RuntimeError('Compile disabled or suppress_errors enabled; eager fallback is forbidden')
            # Use the exact mode adapter used by torch.compile(backend="inductor").
            # This is a checked private Torch 2.1/2.4 dependency, not a substitute backend.
            wrapper = getattr(torch, '_TorchCompileInductorWrapper', None)
            if wrapper is None:
                raise RuntimeError('This Torch lacks the required Inductor mode adapter')
            self.delegate = wrapper(settings.mode, None, settings.dynamic_value)
            # Inductor can itself recognize attention and insert SDPA. Disable
            # FX pattern replacement for this isolated original-Attention experiment.
            self.delegate.apply_options({'pattern_matcher': False})
            self.data['inductor_options'] = self.delegate.config.copy()
            from torch._dynamo.utils import counters
            import torch._dynamo.utils as utils
            metrics = getattr(utils, 'get_compilation_metrics', None)
            if metrics is not None:
                self.metric_ids_start = {id(m) for m in metrics()}
            self.counter_start = {str(k): dict(v) for k, v in counters.items()}
        if self.report:
            self.report.parent.mkdir(parents=True, exist_ok=True)
            self.event_log = self.report.with_suffix('.events.jsonl')
            self.event_log.write_text('')
            self.data['event_log'] = str(self.event_log)
            atexit.register(self.save)
            self.save()

    def observation(self):
        """Lightweight counters read outside generation's timing interval."""
        breaks = 0
        if self.delegate is not None:
            from torch._dynamo.utils import counters
            breaks = (sum(counters['graph_break'].values())
                      - sum(self.counter_start.get('graph_break', {}).values()))
        return dict(backend_invocations=len(self.events), graph_breaks=breaks,
                    compiler_entrypoints=len(self.compiled_functions))

    def snapshot(self):
        data = dict(self.data)
        data['backend_invocations'] = len(self.events)
        data['compiler_entrypoints'] = len(self.compiled_functions)
        data['backend_compile_s'] = sum(e['duration_s'] for e in self.events)
        known = [e['is_recompile'] for e in self.events if e.get('is_recompile') is not None]
        data['recompilation_backend_invocations'] = sum(known) if len(known) == len(self.events) else None
        if self.delegate is not None:
            from torch._dynamo.utils import counters
            data['dynamo_counter_delta'] = {
                str(k): {str(n): count - self.counter_start.get(str(k), {}).get(n, 0)
                         for n, count in value.items()
                         if count != self.counter_start.get(str(k), {}).get(n, 0)}
                for k, value in counters.items()}
            import torch._dynamo.utils as utils
            metrics = getattr(utils, 'get_compilation_metrics', None)
            data['frame_compilation_metrics'] = (
                [asdict(m) for m in metrics() if id(m) not in self.metric_ids_start]
                if metrics is not None else None)
            data['frame_metrics_note'] = 'Version-dependent bounded Torch metrics; null means unavailable.'
        return data

    def save(self):
        if self.report:
            self.report.write_text(json.dumps(self.snapshot(), indent=2, default=str) + '\n')

    def backend(self, graph, inputs):
        if any('scaled_dot_product' in str(n.target) or 'flash_attention' in str(n.target)
               for n in graph.graph.nodes):
            raise RuntimeError('SDPA/Flash is forbidden in this experiment')
        event = dict(index=len(self.events), start_unix_s=time.time(),
                     call_context=dict(self.call_context) if self.call_context is not None else None,
                     inputs=[dict(shape=[str(d) for d in x.shape], dtype=str(x.dtype),
                                  stride=[str(d) for d in x.stride()], device=str(x.device))
                             if isinstance(x, torch.Tensor) else str(x) for x in inputs])
        from torch import _guards
        context = getattr(_guards, 'CompileContext', None)
        compile_id = context.current_compile_id() if context is not None else None
        event['compile_id'] = str(compile_id) if compile_id is not None else None
        ordinal = getattr(compile_id, 'frame_compile_id', None)
        event['is_recompile'] = ordinal > 0 if ordinal is not None else None
        self.events.append(event)
        start = time.perf_counter()
        try:
            compiled = self.delegate(graph, inputs)
            event['status'] = 'compiled'
            self.data['status'] = 'backend_compiled_runtime_not_certified'
            return compiled
        except BaseException as exc:
            from torch._dynamo import exc as dynamo_exc
            restart = getattr(dynamo_exc, 'RestartAnalysis', ())
            event['status'] = 'framework_restart' if isinstance(exc, restart) else 'failed'
            event['traceback'] = traceback.format_exc()
            self.data['status'] = event['status']
            # Propagate everything. Dynamo may handle its own analysis restart;
            # this experiment never retries or substitutes an eager backend.
            raise
        finally:
            event['duration_s'] = time.perf_counter() - start
            # Append one durable event, rather than rewriting the growing report
            # and bounded frame metrics after every compiler callback. Full
            # snapshots are saved outside call timers and at normal process exit.
            if self.report:
                with self.event_log.open('a') as stream:
                    stream.write(json.dumps(event, default=str) + '\n')

    def compile(self, fn, label):
        # A captured bound method has a different identity for every layer.
        # Torch 2.4 guards that identity and exhausts the shared code cache.
        # Pass the module explicitly. Stateful scopes also need separate code
        # caches: Torch 2.4 guards nested modules such as MLP.act by identity.
        owner = fn.__self__ if ismethod(fn) else None
        function = fn.__func__ if owner is not None else fn
        self.targets.append(label)
        isolated = owner is not None and self.settings.scope in (
            'compile-mlp', 'compile-attention', 'compile-block')
        key = (function, owner) if isolated else function
        if key not in self.compiled_functions:
            cache_name = f'strict_entry_{id(self):x}_{label}' if isolated else None
            self.compiled_functions[key] = self._compile_function(function, cache_name)
        compiled = self.compiled_functions[key]
        return MethodType(compiled, owner) if owner is not None else compiled

    def _compile_function(self, fn, cache_name=None):
        # If Dynamo ever skips this frame (disabled/cache limit/unsupported
        # environment), eager execution of the wrapper must fail explicitly.
        def strict_entry(*args, **kwargs):
            if not torch._dynamo.is_compiling():
                raise RuntimeError('Dynamo attempted eager fallback for a compiled target')
            return fn(*args, **kwargs)
        if cache_name is not None:
            # A new function/closure alone still shares Dynamo's code cache.
            # Clone only the entry code object with a unique name; bytecode and
            # the original model function stay unchanged. Keep all guards.
            strict_entry.__code__ = strict_entry.__code__.replace(co_name=cache_name)
        return torch.compile(strict_entry, backend=self.backend, fullgraph=True,
                             dynamic=self.settings.dynamic_value)


def install(model, session):
    scope = session.settings.scope
    if scope == 'original':
        return []
    if model.training or any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Compile experiment requires an eval FP32 model')
    # Work on instances only: no global class/function replacement, no OptimizedModule.
    choices = {'compile-gelu': ('ProGenMLP', 'act'),
               'compile-mlp': ('ProGenMLP', 'forward'),
               'compile-attention': ('ProGenAttention', '_attn'),
               'compile-block': ('ProGenBlock', 'forward')}
    kind, method = choices[scope]
    for path, module in model.named_modules():
        if type(module).__name__ != kind:
            continue
        target = module.act if method == 'act' else module
        attr = 'forward' if method == 'act' else method
        setattr(target, attr, session.compile(getattr(target, attr), f'{path}.{method}'))
    if not session.targets:
        raise RuntimeError(f'No actual {kind} modules found')
    return session.targets
