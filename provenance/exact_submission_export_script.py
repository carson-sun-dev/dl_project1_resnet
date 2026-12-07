"""One authorized local E161 TEST invocation using exact saved inference."""
import hashlib,json,os,shutil,sys,time
from pathlib import Path
ROOT=Path.cwd();RUN=ROOT/'artifacts/refit_full/research_handoff_100/refit_staging/execution_fulltrain/runs/C100_FULL1800_20261205_GRPO'
OUTPUT=ROOT/'artifacts/submissions/C100_FULL1800_STANDALONE_20261205'
CSV=ROOT/'submission_C100_Full1800_standalone.csv'
JOB=ROOT/'artifacts/submission_jobs/C100_FULL1800_STANDALONE_20261205'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2)
if any(p.exists() for p in [OUTPUT,CSV,JOB]):raise FileExistsError('Never repeat inference or overwrite outputs')
a=read(RUN/'adapter/artifact.json');config=read(RUN/'config.json')
ledger=read(ROOT/'artifacts/refit_full/ARCHIVE_MANIFEST.json')
for file in ['config.json','adapter/artifact.json','adapter/adapter_model.safetensors']:
    if sha(RUN/file)!=ledger['files']['research_handoff_100/refit_staging/execution_fulltrain/runs/C100_FULL1800_20261205_GRPO/'+file]['sha256']:raise ValueError('Saved checkpoint differs')
if not a['complete'] or a['kind']!='grpo' or a['step']!=150 or config!=a['config']:raise ValueError('Incomplete or mismatched GRPO adapter')
if config['seed']!=1063 or config['inference']!=dict(batch_size=16,do_sample=False,max_new_tokens=128,num_beams=1,num_return_sequences=1,parser='official',prompt='complement100_v1'):raise ValueError('Saved inference policy differs')
for file,digest in a['identity']['source']['package'].items():
    if sha(RUN/'source/src/grpo_project'/file)!=digest:raise ValueError('Saved code differs')
protected=[*ROOT.glob('submission_*.csv'),*(ROOT/'experiments').glob('V*.json'),ROOT/'artifacts/evaluations/HISTORICAL_LOCAL_20261205/results.json',ROOT/'artifacts/evaluations/UNIFORM_LOCAL_EXPLORATORY_20261204/comparison.json',ROOT/'artifacts/handoffs/20261204_uniform_confirmation/UNIFORM_V4_GATE.json']
protected.append(ROOT/'artifacts/refit_full/research_handoff_100/refit_staging/execution_fulltrain/evaluations/FINAL_GRPO_ONCE/summary.json')
before={p:sha(p) for p in protected}
JOB.mkdir(parents=True)
execution=JOB/'saved_execution_root'
shutil.copytree(RUN/'source',execution,ignore=shutil.ignore_patterns('__pycache__'))
data=execution/'data/official';data.mkdir(parents=True)
for file in ['test.csv','sample_submission.csv']:shutil.copyfile(ROOT/'data/official'/file,data/file)
sys.path.insert(0,str(execution/'src'))
from grpo_project.config import load
from grpo_project.submission import predict_test
from transformers import set_seed
started=time.time()
save(JOB/'invocation.json',{'authorization':'User authorizes exactly one standalone Complement100 Full1800 final GRPO TEST run; no upload, prediction editing, or TEST-based optimization','config':config,'adapter_sha256':a['adapter_sha256'],'script_sha256':sha(__file__),'started_unix':started})
shutil.copyfile(__file__,JOB/'exact_export_script.py')
set_seed(config['seed'])
report=predict_test(execution,load(RUN/'config.json'),RUN/'adapter',OUTPUT)
if not report['valid'] or report['rows']!=600:raise ValueError('Submission verification failed')
for p,digest in before.items():
    if sha(p)!=digest:raise ValueError('Existing record changed')
if sha(RUN/'adapter/adapter_model.safetensors')!=a['adapter_sha256']:raise ValueError('Adapter changed')
with CSV.open('xb') as dest,(OUTPUT/'submission.csv').open('rb') as source:shutil.copyfileobj(source,dest)
for file in ['exact_export_script.py','invocation.json']:shutil.copyfile(JOB/file,OUTPUT/file)
report.update(csv=CSV.name,sha256=sha(CSV),wall_seconds=time.time()-started,prior_protected_records_unchanged=len(before),adapter_sha256=a['adapter_sha256'],paid_GPU=False,upload=False)
save(JOB/'completion.json',report)
print(json.dumps(report,indent=2),flush=True)
