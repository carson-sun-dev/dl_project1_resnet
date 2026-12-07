"""One reporting-only validation pass of the saved Fresh SFT endpoint; never TEST."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'artifacts/refit_full/research_handoff_100/refit_staging/execution_fulltrain'
RUN = BASE / 'runs/C100_FULL1800_20261205_SFT'
JOB = ROOT / 'artifacts/evaluations/FULL1800_FRESH_SFT_REPORT_ONLY_20261207'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)


if JOB.exists():
    raise FileExistsError('This reporting evaluation has already been attempted; never repeat automatically')
config = read(RUN / 'config.json')
artifact = read(RUN / 'adapter/artifact.json')
ledger = read(ROOT / 'artifacts/refit_full/ARCHIVE_MANIFEST.json')['files']
for name in ['config.json', 'adapter/artifact.json', 'adapter/adapter_model.safetensors']:
    key = 'research_handoff_100/refit_staging/execution_fulltrain/runs/' + RUN.name + '/' + name
    if sha(RUN / name) != ledger[key]['sha256']:
        raise ValueError('Saved SFT checkpoint identity differs: ' + name)
if not artifact['complete'] or artifact['kind'] != 'sft' or artifact['step'] != 675 or config != artifact['config']:
    raise ValueError('Require the complete saved Fresh SFT endpoint')
if config['seed'] != 847 or config['inference'] != dict(batch_size=16, do_sample=False,
        max_new_tokens=128, num_beams=1, num_return_sequences=1, parser='official', prompt='complement100_v1'):
    raise ValueError('Saved SFT inference configuration differs')
for name, digest in artifact['identity']['source']['package'].items():
    if sha(RUN / 'source/src/grpo_project' / name) != digest:
        raise ValueError('Saved source differs: ' + name)
protected = [*ROOT.glob('submission_*.csv'), *(ROOT / 'experiments').glob('V*.json'),
             *[p for p in (ROOT / 'artifacts/candidates/V11_C100_FULL1800').rglob('*') if p.is_file()],
             ROOT / 'artifacts/releases/V11_C100_FULL1800.zip',
             BASE / 'evaluations/FINAL_GRPO_ONCE/summary.json',
             RUN / 'adapter/adapter_model.safetensors']
before = {str(p.relative_to(ROOT)): sha(p) for p in protected}
JOB.mkdir(parents=True)
save(JOB / 'protected_before.json', before)
execution = JOB / 'saved_execution_root'
shutil.copytree(RUN / 'source', execution, ignore=shutil.ignore_patterns('__pycache__'))
data = execution / 'data/official'
data.mkdir(parents=True)
shutil.copyfile(ROOT / 'data/official/validation.csv', data / 'validation.csv')
shutil.copyfile(__file__, JOB / 'exact_evaluation_script.py')
sys.path.insert(0, str(execution / 'src'))
os.environ.update(CUDA_VISIBLE_DEVICES='0', HF_HOME=str(ROOT / '.cache/huggingface'),
                  HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4',
                  TOKENIZERS_PARALLELISM='false')
save(JOB / 'invocation.json', dict(purpose='User-authorized reporting only; no model selection',
    split='official validation only', rows=300, config=config, adapter_sha256=artifact['adapter_sha256'],
    script_sha256=sha(Path(__file__)), started_unix=time.time(), paid_resources=False, TEST_access=False))
from grpo_project.evaluate import evaluate
summary = evaluate(execution, config, JOB / 'evaluation', RUN / 'adapter')
for name, digest in before.items():
    if sha(ROOT / name) != digest:
        raise ValueError('Protected artifact changed: ' + name)
save(JOB / 'completion.json', dict(status='complete', validation=summary['validation'],
    evaluation_wall_seconds=summary['evaluation_wall_seconds'], gpu=summary['gpu'],
    adapter_sha256=artifact['adapter_sha256'], protected_files_unchanged=len(before),
    inference_passes=1, model_selection=False, TEST_inference=False, training=False, uploaded=False))
print(json.dumps(read(JOB / 'completion.json'), indent=2), flush=True)
