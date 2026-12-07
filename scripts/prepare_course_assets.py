"""Restore exact private dependencies from independently authorized local assets.

No download, model execution, arithmetic, or trace generation is performed.
Restored files are ignored by Git and excluded from publication archives.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(content):
    return hashlib.sha256(content).hexdigest()


def restore(name, content, expected):
    if digest(content) != expected:
        raise ValueError('Private dependency hash differs: ' + name)
    path = ROOT / name
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
        raise ValueError('Unsafe asset destination')
    if path.exists():
        if path.read_bytes() != content:
            raise FileExistsError('Refusing to replace changed private asset: ' + name)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(content)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--starter-zip', type=Path, required=True)
    parser.add_argument('--targets', type=Path, help='Privately supplied exact saved 1,200-row corpus')
    parser.add_argument('--replay', type=Path, help='Privately supplied exact 600-ID replay manifest')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'RELEASE_MANIFEST.json').read_text(encoding='utf-8'))
    official = json.loads((ROOT / 'official/manifest.json').read_text(encoding='utf-8'))
    if digest(args.starter_zip.read_bytes()) != official['archives']['project2_starterkit.zip']:
        raise ValueError('Original starter archive hash differs')
    with zipfile.ZipFile(args.starter_zip) as archive:
        reward = archive.read('reward.py')
    for name in ('src/grpo_project/reward.py', 'final_model/inference_source/grpo_project/reward.py'):
        restore(name, reward, manifest['external_assets'][name]['sha256'])
    for flag, name in [(args.targets, 'artifacts/C100_FULL1800_20261205/targets.jsonl'),
                       (args.replay, 'experiments/C100_FULL1800_20261205_replay.json')]:
        if flag:
            restore(name, flag.read_bytes(), manifest['external_assets'][name]['sha256'])
    print('Private assets restored locally; no publication or model execution.')
