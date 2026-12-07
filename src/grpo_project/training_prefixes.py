"""Immutable own-verified TRAIN prefixes for native GRPO assistant prefills only."""
import hashlib
import json
import re
from pathlib import Path

from .arithmetic_progress import scaffold_progress_flags
from .data import CSV_HASHES, grpo_dataset_rows, training_rows
from .reward import parse_answer
from .utils import file_hash, json_hash, read_json


def _checked(root, descriptor):
    path = (root / descriptor['path']).resolve()
    if not path.is_relative_to(root) or file_hash(path) != descriptor['sha256']:
        raise ValueError('Training prefix source or manifest hash differs')
    return path


def _source(root, config, source, source_manifest):
    # Local import avoids the SFT/train module dependency during package import.
    from .sft import validated_traces
    fit = training_rows(root, {'train_holdout': config['train_holdout']})
    path, metadata_path = _checked(root, source), _checked(root, source_manifest)
    metadata = read_json(metadata_path)
    if (metadata.get('status') != 'complete' or metadata.get('traces_sha256') != source['sha256']
            or metadata.get('train_holdout') != config['train_holdout']
            or metadata.get('data', {}).get('train.csv') != CSV_HASHES['train.csv']):
        raise ValueError('Own prefix trace provenance or TRAIN split differs')
    traces = validated_traces(fit, path, preserve_text=True)
    official = {row['id']: row for row in fit}
    for row_id, text in traces.items():
        row = official[row_id]
        if parse_answer(text) != int(row['answer']) or not all(scaffold_progress_flags(text, row['expression'])):
            raise ValueError('Training prefixes require fully verified original own TRAIN traces')
    if file_hash(path) != source['sha256'] or file_hash(metadata_path) != source_manifest['sha256']:
        raise ValueError('Own prefix trace source changed while resolving it')
    return traces


def _mixed(row):
    return row['difficulty'] == 'hard' and re.fullmatch(r'[0-9]{2}\s*\*\s*[0-9]{2}\s*-\s*[0-9]{1,2}', row['expression'].strip()) is not None


def _records(rows, traces, seed):
    records = []
    for row in rows:
        text = traces.get(row['id'])
        count = (0, 3, 4)[int.from_bytes(hashlib.sha256(f"{seed}\n{row['expression']}".encode()).digest(), 'big') % 3] if text is not None and _mixed(row) else 0
        prefix = ''.join(text.splitlines(keepends=True)[:count]) if count else ''
        if count and (not prefix.endswith('\n') or len(prefix.splitlines()) != count or 'FINAL' in prefix):
            raise ValueError('Own prefix must preserve exactly three or four complete working lines')
        records.append({'id': row['id'], 'expression': row['expression'], 'prefix_lines': count,
                        'prefix': prefix, 'selected_trace_sha256': hashlib.sha256(text.encode()).hexdigest() if text is not None else None})
    return records


def build_training_prefix_manifest(root, config, source, source_manifest, mix_seed):
    """Return a deterministic manifest; caller publishes it once with an exclusive write."""
    root = Path(root).resolve()
    if type(mix_seed) is not int or mix_seed < 0 or not config.get('train_holdout') or not config.get('train_selection'):
        raise ValueError('Prefix construction requires a seed and explicit TRAIN holdout/replay')
    rows = grpo_dataset_rows(root, config)
    if len(rows) != 480 or len({row['id'] for row in rows}) != 480:
        raise ValueError('Mixed-start experiment requires exactly480 unique eligible TRAIN replay rows')
    traces = _source(root, config, source, source_manifest)
    return {'schema': 1, 'role': 'own_verified_original_TRAIN_prefixes', 'data': {'train.csv': CSV_HASHES['train.csv']},
            'train_holdout': config['train_holdout'], 'train_selection': config['train_selection'],
            'source_traces': source, 'source_manifest': source_manifest, 'mix_seed': mix_seed,
            'assignment': 'SHA256(str(seed)+newline+unchanged expression) modulo3 selects0,3,4; only verified mixed rows eligible',
            'records': _records(rows, traces, mix_seed)}


def load_training_prefixes(root, config, rows=None):
    """Resolve and verify before native training identity creation or resume checks."""
    if 'training_prefixes' not in config:
        return None, None, None
    root = Path(root).resolve()
    descriptor = config['training_prefixes']
    path = _checked(root, descriptor)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != descriptor['sha256']:
        raise ValueError('Training prefix manifest changed while resolving it')
    manifest = json.loads(payload)
    expected = build_training_prefix_manifest(root, config, manifest['source_traces'], manifest['source_manifest'], manifest['mix_seed'])
    if manifest != expected:
        raise ValueError('Training prefix manifest differs from exact own traces, eligible IDs or label-blind assignment')
    rows = grpo_dataset_rows(root, config) if rows is None else rows
    records = manifest['records']
    if len(rows) != 480 or {row['id']: row['expression'] for row in rows} != {record['id']: record['expression'] for record in records}:
        raise ValueError('Training prefix rows do not match all480 current eligible TRAIN IDs/expressions')
    prefixes = {record['id']: record['prefix'] for record in records}
    identity = {**descriptor, 'resolved_sha256': json_hash(records), 'source_traces': manifest['source_traces'],
                'source_manifest': manifest['source_manifest'], 'mix_seed': manifest['mix_seed'],
                'start_counts': {str(count): sum(record['prefix_lines'] == count for record in records) for count in (0, 3, 4)}}
    return prefixes, identity, payload


def snapshot_training_prefixes(run_dir, payload, identity, resume=False):
    """Preserve the exact resolved manifest once; a resume must retain its byte identity."""
    if identity is None:
        return
    path = Path(run_dir) / 'training_prefixes.json'
    if resume:
        if file_hash(path) != identity['sha256']:
            raise ValueError('Saved training prefix manifest differs on resume')
    else:
        if hashlib.sha256(payload).hexdigest() != identity['sha256']:
            raise ValueError('Resolved training prefix bytes differ from their identity')
        with path.open('xb') as stream:
            stream.write(payload)
