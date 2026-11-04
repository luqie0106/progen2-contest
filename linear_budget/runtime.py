"""Identity collection outside every diagnostic/benchmark timer."""
from pathlib import Path


def identity(solution,torch):
    import inspect
    from mlp_native_environment import environment
    from mlp_native_common import sha
    from mlp_native.runtime import load_native
    native=load_native()
    env=environment(torch)
    source=Path(inspect.getsourcefile(type(solution)))
    return dict(runtime=dict(assets={str(p.relative_to(solution.model_dir)):sha(p) for p in sorted(solution.model_dir.glob('*'))
                                     if p.is_file() and p.suffix in ('.json','.bin','.safetensors')},
                             tokenizer_sha256=sha(solution.tokenizer_path),
                             model_source_sha256=sha(Path(__file__).resolve().parents[1]/'progen2/models/progen/modeling_progen.py'),
                             native=dict(path=native.library(),sha256=sha(native.library()),version=native.version())),
                environment={k:env[k] for k in ('torch','hip','arch','precision','tunable','loaded_libraries')},
                extension_sha256=sha(native.__file__),entry_source=dict(path=str(source),sha256=sha(source)))
