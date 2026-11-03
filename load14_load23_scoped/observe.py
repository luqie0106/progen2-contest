"""Record actual callables used during the existing full-step Graph capture."""
import json


def observe_capture(solution, out):
    original_capture = solution._capture
    records = []

    def capture():
        names = ('_joined_projection', '_attention_fn', '_rope_cache', '_compiled_tail')
        originals = {name: getattr(solution, name) for name in names}
        counts = {name: 0 for name in names}
        record = dict(shape=list(solution._key),
                      projection=originals['_joined_projection'].__module__+'.'+originals['_joined_projection'].__qualname__,
                      attention=originals['_attention_fn'].__module__+'.'+originals['_attention_fn'].__qualname__,
                      fused_step=solution._step.__func__ is type(solution)._fused_step)

        def wrap(name):
            def call(*args, **kwargs):
                counts[name] += 1
                return originals[name](*args, **kwargs)
            return call

        for name in names:
            setattr(solution, name, wrap(name))
        try:
            original_capture()
        finally:
            for name, method in originals.items():
                setattr(solution, name, method)
        record['calls'] = counts
        records.append(record)
        (out/'capture-callables.json').write_text(json.dumps(records, indent=2)+'\n')

    solution._capture = capture
