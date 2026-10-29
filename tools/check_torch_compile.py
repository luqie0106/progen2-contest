#!/usr/bin/env python3
"""Control-flow tests only; real compiler execution is probe_torch_compile.py."""
import atexit
import copy
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch_compile.core import Session, Settings, install
from torch_compile.fixtures import definitions


class CompileChecks(unittest.TestCase):
    def test_settings(self):
        for kwargs in (dict(scope='sdpa'), dict(mode='unknown'), dict(dynamic='yes')):
            with self.assertRaises(ValueError):
                Settings(**kwargs)
        self.assertIsNone(Settings().dynamic_value)
        self.assertTrue(Settings(dynamic='true').dynamic_value)
        self.assertFalse(Settings(dynamic='false').dynamic_value)

    def test_original_never_calls_compile(self):
        ns, config = definitions()
        model = ns['ProGenBlock'](config).eval()
        original = model.forward
        with patch('torch.compile', side_effect=AssertionError('must not compile')):
            session = Session(Settings('original'))
            self.assertEqual(install(model, session), [])
        self.assertEqual(model.forward, original)

    def test_scopes_are_instance_local_and_preserve_parameters(self):
        ns, config = definitions()
        for scope, target in (('compile-gelu', 'mlp.act'), ('compile-mlp', 'mlp.forward'),
                              ('compile-attention', 'attn._attn'), ('compile-block', '.forward')):
            ref = ns['ProGenBlock'](config).eval()
            opt = copy.deepcopy(ref)
            calls = []
            def fake_compile(fn, **kwargs):
                calls.append(kwargs)
                return fn
            with patch('torch.compile', side_effect=fake_compile):
                session = Session(Settings(scope))
                install(opt, session)
            self.assertEqual(session.targets, [target])
            self.assertTrue(calls[0]['fullgraph'])
            self.assertEqual(list(ref.state_dict()), list(opt.state_dict()))
            self.assertIs(type(ref), type(opt))
            for a, b in zip(ref.parameters(), opt.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertNotIn('forward', ref.__dict__)

    def test_27_instances_have_scope_appropriate_code_caches(self):
        # Structural regression for the exact Torch 2.4 fn-ID guard: newer
        # Dynamo versions can hide it by generalizing bound methods themselves.
        ns, config = definitions()
        for scope in ('compile-gelu', 'compile-mlp', 'compile-attention', 'compile-block'):
            model = torch.nn.ModuleList([ns['ProGenBlock'](config) for _ in range(27)]).eval()
            entries = []
            def fake_compile(fn, **kwargs):
                entries.append(fn)
                return fn
            with patch('torch.compile', side_effect=fake_compile):
                session = Session(Settings(scope))
                install(model, session)
            self.assertEqual(len(session.targets), 27)
            count = 1 if scope == 'compile-gelu' else 27
            self.assertEqual(len(entries), count)
            self.assertEqual(len({entry.__code__ for entry in entries}), count)
            self.assertEqual(session.snapshot()['compiler_entrypoints'], count)
            for entry in entries:
                captured = dict(zip(entry.__code__.co_freevars,
                                    (c.cell_contents for c in entry.__closure__)))
                self.assertEqual(set(captured), {'fn'})
                self.assertIsInstance(captured['fn'], type(lambda: None))
                self.assertFalse(hasattr(captured['fn'], '__self__'))
            if scope == 'compile-gelu':
                methods = [block.mlp.act.forward for block in model]
                owners = [block.mlp.act for block in model]
            elif scope == 'compile-mlp':
                methods = [block.mlp.forward for block in model]
                owners = [block.mlp for block in model]
            elif scope == 'compile-attention':
                methods = [block.attn._attn for block in model]
                owners = [block.attn for block in model]
            else:
                methods = [block.forward for block in model]
                owners = list(model)
            for index, (method, owner) in enumerate(zip(methods, owners)):
                self.assertIs(method.__func__, entries[0 if count == 1 else index])
                self.assertIs(method.__self__, owner)
            independent = Session(Settings(scope))
            with patch('torch.compile', side_effect=fake_compile):
                install(ns['ProGenBlock'](config).eval(), independent)
            self.assertEqual(len(entries), count + 1)
            if count > 1:
                self.assertNotIn(entries[-1].__code__, {e.__code__ for e in entries[:-1]})

    def test_backend_error_propagates(self):
        session = Session(Settings())
        graph = torch.fx.symbolic_trace(lambda x: x.sin())
        with patch.object(session, 'delegate', side_effect=RuntimeError('compiler failed')):
            with self.assertRaisesRegex(RuntimeError, 'compiler failed'):
                session.backend(graph, [torch.ones(2)])
        self.assertEqual(session.events[-1]['status'], 'failed')

    def test_nested_activation_identity_guards_keep_per_instance_cache(self):
        # Deliberately require object identity even on newer Dynamo versions.
        # This is frontend/guard validation, not an Inductor capability test.
        class Guarded(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.act = torch.nn.ReLU()
                self.expected_identity = id(self.act)

            def forward(self, x):
                if id(self.act) != self.expected_identity:
                    raise RuntimeError('activation changed')
                return self.act(x)

        session = Session(Settings('compile-mlp'))
        session.delegate = lambda graph, inputs: graph.forward
        models = [Guarded().eval() for _ in range(27)]
        compiled = [session.compile(m.forward, str(i)) for i, m in enumerate(models)]
        x = torch.tensor([-1., 2.])
        with torch.inference_mode():
            for fn in compiled:
                torch.testing.assert_close(fn(x), torch.tensor([0., 2.]))
            self.assertEqual(len(session.events), 27)
            for fn in compiled:
                torch.testing.assert_close(fn(x), torch.tensor([0., 2.]))
            self.assertEqual(len(session.events), 27)

    def test_event_journal_and_call_context_do_not_rewrite_each_callback(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'backend.json'
            session = Session(Settings(), path)
            self.addCleanup(atexit.unregister, session.save)
            try:
                graph = torch.fx.symbolic_trace(lambda x: x.sin())
                session.delegate = lambda gm, inputs: gm.forward
                context = dict(load_id='fixture', phase='measured', iteration=1)
                session.call_context = context
                session.backend(graph, [torch.ones(2)])
                context['phase'] = 'changed_after_compile'
                journal = [json.loads(line) for line in path.with_suffix('.events.jsonl').read_text().splitlines()]
                self.assertEqual(journal[0]['call_context']['phase'], 'measured')
                self.assertEqual(journal[0]['index'], 0)
                self.assertEqual(journal[0]['status'], 'compiled')
                self.assertEqual(json.loads(path.read_text())['backend_invocations'], 0)
                self.assertEqual(session.observation()['backend_invocations'], 1)
                session.save()
                self.assertEqual(json.loads(path.read_text())['backend_invocations'], 1)
            finally:
                atexit.unregister(session.save)

    def test_eager_fallback_is_rejected(self):
        session = Session(Settings())
        with patch('torch.compile', side_effect=lambda fn, **kw: fn):
            fn = session.compile(lambda x: x + 1, 'trap')
        with self.assertRaisesRegex(RuntimeError, 'eager fallback'):
            fn(torch.ones(2))

    def test_disabled_environment_and_missing_compile(self):
        import torch._dynamo.config as config
        with config.patch(suppress_errors=True):
            with self.assertRaisesRegex(RuntimeError, 'fallback is forbidden'):
                Session(Settings())
        with patch('torch.compile', None):
            with self.assertRaisesRegex(RuntimeError, 'unavailable'):
                Session(Settings())

    def test_sdpa_graph_is_rejected(self):
        session = Session(Settings())
        graph = torch.fx.symbolic_trace(
            lambda q: torch.nn.functional.scaled_dot_product_attention(q, q, q))
        with self.assertRaisesRegex(RuntimeError, 'SDPA/Flash'):
            session.backend(graph, [torch.ones(1, 1, 2, 8)])

    def test_graph_break_fails_without_eager_execution(self):
        session = Session(Settings())
        def broken(x):
            torch._dynamo.graph_break()
            return x + 1
        fn = session.compile(broken, 'deliberate_graph_break')
        with self.assertRaises(torch._dynamo.exc.Unsupported):
            fn(torch.ones(2))
        self.assertEqual(session.events, [])

    def test_official_loader_with_model_loading_mocked(self):
        import public_test
        from baseline.solution import Solution as Baseline
        ns, config = definitions()
        def initialize(instance, model_dir, tokenizer_path, device):
            instance.model = ns['ProGenBlock'](config).eval()
            instance.device = torch.device(device)
        with patch.object(Baseline, '__init__', initialize):
            with patch.dict('os.environ', {'PROGEN_COMPILE_SCOPE': 'original'}):
                solution = public_test.load_solution(ROOT / 'torch_compile', ROOT, ROOT / 'unused.json', 'cpu')
        self.assertIs(type(solution).generate, Baseline.generate)
        self.assertIs(type(solution).reset, Baseline.reset)
        self.assertEqual(solution.metadata['backend'], 'none')

    def test_interface_import(self):
        from torch_compile.solution import Solution
        from baseline.solution import Solution as Baseline
        self.assertIs(Solution.generate, Baseline.generate)
        self.assertIs(Solution.reset, Baseline.reset)


if __name__ == '__main__':
    unittest.main()
