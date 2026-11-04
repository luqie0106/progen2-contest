#!/usr/bin/env bash
set -euo pipefail
results=/public/home/xdzs2026_b0651/results
repo="$results/load23-joined-pUkqwp3z"
base=48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01
mode="${1:-verifier-cost}"
case "$mode" in verifier-cost|load3-trace) ;; *) echo "Unknown diagnostic mode: $mode" >&2; exit 2;; esac
cd "$repo"
test "$(pwd -P)" = "$repo"
git status --short --branch
test -z "$(git status --porcelain --untracked-files=no)"
commit=$(git rev-parse HEAD)
git merge-base --is-ancestor "$base" "$commit"
git diff --quiet "$base" "$commit" -- . ':(exclude)tools/run_load23_verifier_cost.sh' ':(exclude)tools/load3_graph_trace.py'
test -s progen2/checkpoints/progen2-medium/pytorch_model.bin
ls -lh submission/solution.py tools/multi_token_probe.py multi_token_verification/recovery.py
export PROGEN_MLP_NATIVE_SO="$repo/.cache/torch_extensions/progen_mlp_native_d9b8d6505cff/progen_mlp_native_d9b8d6505cff.so"
printf '%s  %s\n' 0b33487fc5c61f9f00ade6a264d35c306f345746fab38a1e2cde755e6fbc250b "$PROGEN_MLP_NATIVE_SO" | sha256sum -c -
export PYTORCH_TUNABLEOP_ENABLED=0 PYTORCH_TUNABLEOP_TUNING=0
export PROGEN_QKV_GROUPED=1 PROGEN_QK_JOINT_ROPE=1 CAP288_EFFECTIVE_BATCHES=1,4,8
export PYTHONHASHSEED=20261103
run_dir=$(python - "$results" <<'PY'
import sys
from pathlib import Path
from tools.run_storage import create_run_dir
print(create_run_dir(Path(sys.argv[1]), Path.cwd()))
PY
)
export CAP288_EFFECTIVE_RUN="$run_dir"
export TRITON_CACHE_DIR="$run_dir/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$run_dir/cache/inductor"
echo "RESULT_DIRECTORY=$run_dir"
finish() {
    code=$?
    trap - EXIT
    python - "$run_dir" "$code" <<'PY'
import sys, tarfile
from pathlib import Path
from tools.run_storage import set_run_permissions
run = Path(sys.argv[1])
(run / 'exit_code.txt').write_text(sys.argv[2] + '\n')
set_run_permissions(run)
archive = run.with_suffix('.tar')
with tarfile.open(archive, 'w', dereference=False) as tar:
    tar.add(run, arcname=run.name, filter=lambda e: None if e.name.split('/')[1:2] in (['cache'], ['.cache']) else e)
archive.chmod(0o777)
print('EVIDENCE_TAR=' + str(archive))
PY
    exit "$code"
}
trap finish EXIT
python -u - "$run_dir" "$commit" "$mode" <<'PY' 2>&1 | tee "$run_dir/probe.log"
import inspect
import json
import statistics
import sys
import time
from pathlib import Path

root = Path.cwd()
out = Path(sys.argv[1])
sys.path.insert(0, str(root / 'tools'))
from cap288_effective_length.runtime import install_run_cache
install_run_cache()
import public_test as contest
contest.configure_runtime()
import torch
from mlp_native_environment import environment, require_runtime
from mlp_native_common import sha, write
from tools.cross_module_gemm_worker import pin_verified_extension
from tools.multi_token_probe import check_probe, probe_screen
from multi_token_verification.recovery import Solution as Recovery

torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.cuda.tunable.enable(False)
torch.cuda.tunable.tuning_enable(False)
before = environment(torch)
require_runtime(torch, before)
assert str(before['arch']).startswith('gfx936')
write(out / 'environment-before.json', before)
pre = json.loads((root / 'fc_out_full/prerequisite.json').read_text())['runtime_identity']
assert all(before[key] == value for key, value in pre['environment'].items()
           if key != 'loaded_libraries')
gate = out / 'native-prerequisite'
gate.mkdir()
write(gate / 'runtime.json', dict(extension_sha256=pre['extension_sha256']))
pin_verified_extension(gate, out)
model = contest.load_solution(root / 'submission', root / 'progen2/checkpoints/progen2-medium',
                              root / 'progen2/tokenizer.json', 'cuda:0')
from mlp_native.runtime import load_native
native = load_native()
assets = {p.name: sha(p) for p in sorted(model.model_dir.iterdir())
          if p.is_file() and p.suffix in ('.json', '.bin', '.safetensors')}
expected_model = pre['runtime']
assert assets == expected_model['assets']
assert sha(model.tokenizer_path) == expected_model['tokenizer_sha256']
assert sha(inspect.getsourcefile(type(model.model.transformer))) == expected_model['model_source_sha256']
assert sha(native.__file__) == pre['extension_sha256']
cases = json.loads((root / 'public_test_data/public_cases.json').read_text())['loads']
targets = cases[1:3]
trace_only = sys.argv[3] == 'load3-trace'
if trace_only:
    targets = targets[1:]
result = dict(status='running', commit=sys.argv[2], model_metadata=model.metadata,
              assets=assets, native_sha256=sha(native.__file__),
              precision=dict(parameters_fp32=all(p.dtype == torch.float32 for p in model.model.parameters()),
                             tf32=torch.backends.cuda.matmul.allow_tf32,
                             matmul=torch.get_float32_matmul_precision()),
              integration=[], slow_tail=[])
def save():
    write(out / 'result.json', result)
save()
assert result['precision']['parameters_fp32']
for case in targets:
    for _ in range(3):
        model.reset()
        model.generate(case['warmup_prefixes'], case['new_tokens'])
    samples = []
    for _ in range(5):
        model.reset()
        torch.cuda.synchronize(model.device)
        start = time.perf_counter()
        tokens = model.generate(case['prefixes'], case['new_tokens'])
        torch.cuda.synchronize(model.device)
        elapsed = time.perf_counter() - start
        assert tokens == case['reference_outputs']
        samples.append(elapsed)
    result['integration'].append(dict(load=case['id'], samples_s=samples, exact=True))
    save()
if trace_only:
    from tools.load3_graph_trace import profile
    result['trace'] = profile(model, targets[0], torch, out, root)
    after = environment(torch)
    write(out / 'environment-after.json', after)
    assert all(after[key] == value for key, value in pre['environment'].items())
    result['status'] = 'completed'
    save()
    print('LOAD3_GRAPH_TRACE_PASS')
    sys.exit(0)
model._bind_fc(False)
probe_screen(model, cases, result, save, torch, out, False)

# Reuse the existing mixed-position single-step Graph implementation.
# Hold the staged positions fixed and time input copies, replay and download.
with torch.cuda.device(model.device), torch.inference_mode(), model._math():
    for case in targets:
        length = case['prefix_tokens']
        capacity = length + case['new_tokens']
        model._allocate(1, capacity)
        Recovery.prepare_fallback(model, 2, capacity, all_buckets=True)
        encoded = [model.tokenizer.encode(p).ids for p in case['prefixes'][:2]]
        prefill = model.model(input_ids=torch.tensor(encoded, device=model.device),
                              use_cache=True, return_dict=True)
        for layer, (key, value) in enumerate(prefill.past_key_values):
            model._row_keys[layer][:, :, :length].copy_(key)
            model._row_values[layer][:, :, :length].copy_(value)
        logits = prefill.logits[:, -1].index_select(-1, model.allowed_ids)
        pending = model.allowed_ids[logits.argmax(dim=-1)].view(2, 1)
        del prefill
        positions = torch.full((2,), length, dtype=torch.long, device=model.device)
        sizes = torch.ones_like(positions)
        model._rows_clean = False
        for batch in (1, 2):
            x, pos = pending[:batch], positions[:batch]
            expected = model._verify_rows(x, pos, sizes[:batch], single_native=(batch == 1)).cpu().tolist()
            for _ in range(3):
                assert Recovery.fallback_predictions(model, x, pos).cpu().tolist() == expected
            times = []
            for _ in range(10):
                torch.cuda.synchronize(model.device)
                start = time.perf_counter()
                actual = Recovery.fallback_predictions(model, x, pos).cpu().tolist()
                times.append((time.perf_counter() - start) * 1e3)
                assert actual == expected
            result['slow_tail'].append(dict(load=case['id'], batch=batch, samples_ms=times,
                                            median_ms=statistics.median(times), exact=True))
            save()
        model.reset()
after = environment(torch)
write(out / 'environment-after.json', after)
assert all(after[key] == value for key, value in pre['environment'].items())
result['status'] = 'completed'
write(out / 'offline-check.json', check_probe(result))
save()
print('VERIFIER_COST_DIAGNOSTIC_PASS')
PY
