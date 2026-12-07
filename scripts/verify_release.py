"""Standard-library release integrity check; no model or network operations."""
import argparse,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
m=json.loads((root/'RELEASE_MANIFEST.json').read_text())
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--require-inference',action='store_true')
parser.add_argument('--require-training',action='store_true')
args=parser.parse_args()
for name,expected in m['files'].items():
    p=root/name
    if p.is_symlink() or not p.resolve().is_relative_to(root) or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
        raise ValueError('Release integrity failed:'+name)
allowed=set(m['files'])|{'RELEASE_MANIFEST.json'}
external=m.get('external_assets',{})
local_execution=args.require_inference or args.require_training
official=json.loads((root/'official/manifest.json').read_text())
for p in root.rglob('*'):
    name=p.relative_to(root).as_posix()
    if p.is_file() and '.git' not in p.relative_to(root).parts and '__pycache__' not in p.parts:
        parts=p.relative_to(root).parts
        if local_execution and (parts[0] in {'.venv','.cache','data','runs','evaluations'}
                or any(part.endswith('.egg-info') for part in parts)
                or name.startswith('official/starter/')):
            continue
        if local_execution and name in official['archives']:
            if hashlib.sha256(p.read_bytes()).hexdigest()!=official['archives'][name]:
                raise ValueError('Original course archive hash differs: '+name)
            continue
        if name not in allowed and name not in external:
            raise ValueError('Unreviewed publication payload: '+name)
for name,asset in external.items():
    p=root/name
    if p.exists() and (p.is_symlink() or not p.resolve().is_relative_to(root) or hashlib.sha256(p.read_bytes()).hexdigest()!=asset['sha256']):
        raise ValueError('External asset integrity failed: '+name)
    if not p.exists() and (args.require_training or args.require_inference and asset['required_for']=='inference'):
        raise FileNotFoundError('Restore private dependency with scripts/prepare_course_assets.py: '+name)
print('Verified',len(m['files']),'publication files;adapter and CSV unchanged;no model execution.')
print('Private course dependencies are excluded; see docs/DATA_REDISTRIBUTION_AUDIT.md.')
