"""One TRAIN-only reassociation pilot; all result values come from frozen E106.

Reuse the concrete E116 copied-context grammar/collector pattern. For the same
original questions, subtract c from the units partial product before combining
it with the scaled tens partial product. Only a Boolean TRAIN verifier solves
claimed operations; neither the decoder nor prompts receive corrected values.
"""
import argparse
import json
import re
import time
from pathlib import Path

from grpo_project.compliance import parameter_inventory
from grpo_project.config import MODEL, REVISION, budget, config_hash, load
from grpo_project.data import CSV_HASHES
from grpo_project.reward import INVALID, parse_answer
from grpo_project.tracking import append_jsonl
from grpo_project.utils import file_hash, json_hash, read_json, run_lock

if __package__:
    from . import mine_scaffolded_arithmetic as arithmetic
else:
    import mine_scaffolded_arithmetic as arithmetic

fresh, column = arithmetic.fresh, arithmetic.column
WIDTHS = (3, 3, 3, 4, 4, 4)
SIGNED = (False, False, True, False, True, True)
STEP_FLAGS = tuple('step_' + name + '_correct' for name in 'pqtsr')
DEFINITION = ('{b} * {a_tens} = {P}', '{b} * {a_units} = {Q}', '{Q} - {c} = {T}',
              '10 * {P} = {S}', '{S} + {T} = {R}', 'FINAL: {F}')
GENERATION_SEED, GATE = 841, 12
_LOADED_HELPERS = {Path(module.__file__).name: file_hash(module.__file__)
                   for module in (arithmetic, fresh, column)}


class SubtractFirstScaffold(arithmetic.ArithmeticScaffold):
    """Copied original/prior-own strings only; syntax never computes an RHS."""
    def __init__(self, tokenizer, expression):
        super().__init__(tokenizer, expression)
        minus = tokenizer.encode('-', add_special_tokens=False)
        if (len(minus) != 1 or minus[0] in {*self.digit_ids, self.eos, self.pad}
                or tokenizer.decode(minus, skip_special_tokens=False, clean_up_tokenization_spaces=False) != '-'):
            raise ValueError('A model-chosen minus sign must have one exact separate token')
        self.minus = minus[0]
        longest = [('-' if signed else '') + '9' * width for signed, width in zip(SIGNED, WIDTHS, strict=True)]
        self.maximum_tokens = (sum(len(self.literal(field, longest[:field])) for field in range(6))
                               + sum(WIDTHS) + sum(SIGNED) + 1)
        if self.maximum_tokens > 128:
            raise ValueError('Every subtract-first scaffold must fit the128-token cap')

    def number(self, raw):
        return tuple(self.minus if char == '-' else self.digits[char] for char in raw)

    def literal(self, field, values):
        number, syntax = self.number, self.syntax
        if field in (0, 1):
            prefix = () if field == 0 else syntax['\n']
            return prefix + number(self.b) + syntax[' * '] + number(self.a[field]) + syntax[' = ']
        if field == 2:
            return syntax['\n'] + number(values[1]) + syntax[' - '] + number(self.c) + syntax[' = ']
        if field == 3:
            return syntax['\n'] + number('10') + syntax[' * '] + number(values[0]) + syntax[' = ']
        if field == 4:
            return syntax['\n'] + number(values[3]) + syntax[' + '] + number(values[2]) + syntax[' = ']
        if field == 5:
            return syntax['\nFINAL: ']
        raise ValueError('Unknown subtract-first scaffold field')

    def allowed(self, generated):
        # The signed-number state follows the existing other-form scaffold.
        tokens, position, values = list(generated), 0, []
        for field, width in enumerate(WIDTHS):
            for expected in self.literal(field, values):
                if position == len(tokens):
                    return [expected]
                if tokens[position] != expected:
                    raise ValueError('Prefix violates a copied arithmetic-context literal')
                position += 1
            negative = position < len(tokens) and tokens[position] == self.minus
            if negative:
                if not SIGNED[field]:
                    raise ValueError('Unsigned partial product cannot begin with a minus sign')
                position += 1
            if position == len(tokens):
                return ([token for token in self.digit_ids if token != self.zero] if negative
                        else [*self.digit_ids, *([self.minus] if SIGNED[field] else [])])
            digits = []
            while position < len(tokens) and tokens[position] in self.reverse_digits:
                if (len(digits) >= width or digits and digits[0] == self.zero
                        or negative and not digits and tokens[position] == self.zero):
                    raise ValueError('Prefix violates result width, leading-zero, or negative-zero syntax')
                digits.append(tokens[position])
                position += 1
            if not digits:
                raise ValueError('Scaffold requires a model-chosen result digit')
            values.append(('-' if negative else '') + ''.join(self.reverse_digits[token] for token in digits))
            delimiter = self.literal(field + 1, values)[0] if field < 5 else self.eos
            if position == len(tokens):
                return ([delimiter] if digits[0] == self.zero or len(digits) == width
                        else [*self.digit_ids, delimiter])
            if field == 5:
                if tokens[position] != self.eos or any(token not in (self.eos, self.pad) for token in tokens[position + 1:]):
                    raise ValueError('Only EOS and finished-sequence padding may follow the final integer')
                return [self.eos]
        raise ValueError('Unreachable subtract-first scaffold state')

    def identity(self):
        return {'definition': DEFINITION, 'copied_original_operands': {'a': self.a, 'b': self.b, 'c': self.c},
                'digit_token_ids': self.digits, 'minus_token_id': self.minus, 'punctuation_token_ids': self.syntax,
                'signed_result_fields': SIGNED, 'result_max_magnitude_digits': WIDTHS,
                'maximum_tokens_including_eos': self.maximum_tokens, 'eos_token_id': self.eos, 'pad_token_id': self.pad,
                'computed_result_values_forced': False, 'label_available_to_grammar': False}


def prompt_for(row):
    arithmetic.operands(row['expression'])
    return [{'role': 'user', 'content': ('Calculate ' + row['expression'] + '. Use plain arithmetic working. '
        'Multiply the second factor by the tens digit of the first factor, then by its units digit. '
        'Subtract the original last number from the units partial product, keeping its minus sign if negative. '
        'Multiply the tens partial product by 10, then add the reduced units partial product. '
        'Output the five scaffolded arithmetic lines followed by FINAL: integer.')}]


def verify_trace(row, text):
    """TRAIN-only acceptance flags; no calculated values or corrections returned."""
    a, b, c = arithmetic.operands(row['expression'])
    if row['difficulty'] != 'hard':
        raise ValueError('Subtract-first verifier accepts original hard-mixed TRAIN rows only')
    final = parse_answer(text)
    result = {'grammar_valid': False, 'bindings_valid': False, **dict.fromkeys(STEP_FLAGS, False),
              'all_claimed_steps_valid': False, 'final_correct': final != INVALID and final == int(row['answer']),
              'final_matches_result': False, 'independently_verified': False}
    lines, values = text.strip().splitlines(), []
    if len(lines) != 6:
        return result
    for field, width in enumerate(WIDTHS):
        left = (f'{b} * {a[0]} = ' if field == 0 else f'{b} * {a[1]} = ' if field == 1
                else f'{values[1]} - {c} = ' if field == 2 else f'10 * {values[0]} = ' if field == 3
                else f'{values[3]} + {values[2]} = ' if field == 4 else 'FINAL: ')
        integer = rf"(0|{'-?' if SIGNED[field] else ''}[1-9][0-9]{{0,{width - 1}}})"
        match = re.fullmatch(re.escape(left) + integer, lines[field].strip())
        if match is None:
            return result
        values.append(match[1])
    result['grammar_valid'] = result['bindings_valid'] = True
    p, q, reduced, scaled, remainder, final_claim = map(int, values)
    checks = (p == int(b) * int(a[0]), q == int(b) * int(a[1]), reduced == q - int(c),
              scaled == 10 * p, remainder == scaled + reduced)
    result.update(zip(STEP_FLAGS, checks, strict=True))
    result['all_claimed_steps_valid'] = all(checks)
    result['final_matches_result'] = final_claim == remainder and final == remainder
    result['independently_verified'] = all(checks) and result['final_correct'] and result['final_matches_result']
    return result


def candidate(row, text, tokens, grammar):
    tokens = list(tokens)
    if grammar.eos in tokens:
        tokens = tokens[:tokens.index(grammar.eos) + 1]
    verification, complete = verify_trace(row, text), grammar.complete(tokens)
    return {'completion': text, 'token_ids': tokens, 'new_tokens': len(tokens), 'grammar_complete': complete,
            'at_training_cap': len(tokens) >= 128, 'verification': verification,
            'eligible_for_student': complete and verification['independently_verified'] and len(tokens) <= 128}


def condition_counts(candidates):
    flags = ('grammar_valid', 'bindings_valid', *STEP_FLAGS, 'all_claimed_steps_valid',
             'final_correct', 'final_matches_result', 'independently_verified')
    return {'candidates': len(candidates), **{key: sum(item['verification'][key] for item in candidates) for key in flags},
            'grammar_complete': sum(item['grammar_complete'] for item in candidates),
            'eligible_at_128_tokens': sum(item['eligible_for_student'] for item in candidates)}


def cpu_preflight(root, rows):
    from transformers import AutoTokenizer
    snapshot = Path(root) / '.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots' / REVISION
    source = str(snapshot) if (snapshot / 'tokenizer.json').is_file() else MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION, local_files_only=True, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    grammars = {row['id']: SubtractFirstScaffold(tokenizer, row['expression']) for row in rows}
    return tokenizer, grammars, {'completed_before_gpu_model_loading': True, 'cached_tokenizer_only': True,
        'maximum_tokens_including_eos': max(grammar.maximum_tokens for grammar in grammars.values())}


def teacher_artifact(root, config, adapter):
    from safetensors import safe_open
    artifact = fresh.teacher_artifact(root, config, adapter)
    identity = artifact.get('identity', {})
    if (identity.get('config') != config or identity.get('config_hash') != config_hash(config)
            or identity.get('data', {}).get('train.csv') != CSV_HASHES['train.csv']
            or 'warm_start_sha256' in identity or not identity.get('frozen_base_sha256')
            or read_json(adapter.parent / 'identity.json') != identity):
        raise ValueError('Subtract-first teacher requires the complete fresh E106 training identity')
    with safe_open(adapter / 'adapter_model.safetensors', framework='pt', device='cpu') as tensors:
        actual = sum(tensors.get_tensor(name).numel() for name in tensors.keys())
    if actual != 955392 or actual != budget(config['lora']):
        raise ValueError('Actual frozen E106 adapter parameter count differs')
    return artifact


def mine(root, config, adapter, output, preflight_only=False, scope='pilot'):
    root = Path(root).resolve()
    config = fresh.fresh_config(root, config)
    rows = arithmetic.collection_rows(root, config, scope)
    _, preflight_grammars, preflight = cpu_preflight(root, rows)
    if preflight_only:
        return {'status': 'cpu_preflight_only', 'cpu_preflight': preflight, 'ids': [row['id'] for row in rows],
                'sample_seed': column.SAMPLE_SEED, 'generation_seed': GENERATION_SEED, 'full_collection_gate_questions': GATE}
    adapter, output = (root / adapter).resolve(), (root / output).resolve()
    if not output.is_relative_to(root) or output.suffix != '.jsonl':
        raise ValueError('Use a new Project2 .jsonl output')
    with run_lock(output.with_suffix('.run.lock')):
        return _mine_locked(root, config, adapter, output, rows, preflight_grammars, preflight, scope)


def _mine_locked(root, config, adapter, output, rows, preflight_grammars, preflight, scope):
    import torch
    from transformers import set_seed
    from grpo_project.modeling import load_base
    from grpo_project.predict import load_adapter

    artifact = teacher_artifact(root, config, adapter)
    raw_path, manifest_path, snapshots = output.with_suffix('.candidates.jsonl'), output.with_suffix('.manifest.json'), output.with_suffix('.sources')
    if any(path.exists() for path in (output, raw_path, manifest_path, snapshots)):
        raise FileExistsError('Subtract-first pilot outputs already exist; never overwrite')
    source_names = ['scripts/mine_subtract_first.py', 'scripts/mine_scaffolded_arithmetic.py',
        'scripts/mine_fresh_columns.py', 'scripts/mine_column_scratchpad.py', 'scripts/build_fresh_research_split.py',
        fresh.CONFIG, column.HOLDOUT['path'], *('src/grpo_project/' + path.name for path in (root / 'src/grpo_project').glob('*.py'))]
    sources = {name: file_hash(root / name) for name in source_names}
    if any(sources['scripts/' + name] != sha for name, sha in _LOADED_HELPERS.items()):
        raise ValueError('Imported helper differs from its frozen source')
    adapter_files = {name: file_hash(adapter / name) for name in ('artifact.json', 'adapter_model.safetensors', 'adapter_config.json')}
    output.parent.mkdir(parents=True, exist_ok=True)
    for path in (output, raw_path):
        with path.open('x', encoding='utf-8'):
            pass
    for name in source_names:
        target = snapshots / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    (snapshots / 'teacher_artifact.json').write_bytes((adapter / 'artifact.json').read_bytes())
    model, before, after, status = None, None, None, 'failed'
    started = time.monotonic()
    report = {'model': MODEL, 'revision': REVISION, 'teacher': 'fresh E106 SFT-only', 'config': config,
        'config_hash': config_hash(config), 'adapter': adapter.relative_to(root).as_posix(), 'adapter_files': adapter_files,
        'teacher_identity_sha256': json_hash(artifact['identity']), 'data': {'train.csv': CSV_HASHES['train.csv']},
        'train_holdout': column.HOLDOUT, 'sample_seed': column.SAMPLE_SEED, 'generation_seed': GENERATION_SEED,
        'ids': [row['id'] for row in rows], 'sources': sources, 'cpu_preflight': preflight,
        'condition': 'unhinted', 'group_size': 8, 'temperature': .8, 'max_new_tokens': 128, 'batch_questions': 4,
        'scaffold_definition': DEFINITION, 'result_max_magnitude_digits': WIDTHS, 'signed_result_fields': SIGNED,
        'hypothesis': 'Subtract the small original c from units partial Q before adding scaled tens partial S; same five operations as E116.',
        'seed_control': 'Original E116 unhinted generation seed841 and original seed842 question ordering, same16 questions.',
        'full_collection_gate_questions': GATE, 'gate_scope': 'Pilot trace yield only; not student accuracy.',
        'constraint_scope': 'Copied original operands/prior MODELclaims only; every RHS/sign and FINAL is model-chosen.',
        'verifier_scope': 'TRAIN-only Boolean accept/reject; no corrected numerical targets/new problems.',
        'submission_inference': 'Unchanged unconstrained native single greedy completion.'}
    if scope == 'full':
        report['scope'] = scope
        report['seed_control'] = 'Same seed841 generation and seed842 hash ordering as pilot; all240 v3 FIT hard-mixed rows.'
    try:
        model, tokenizer, _ = load_base(config)
        model = load_adapter(model, config, adapter)
        model.eval()
        inventory = parameter_inventory(model, config['lora'], training=False)
        if inventory['adapter_parameters'] != 955392:
            raise ValueError('Loaded frozen teacher actual LoRA count differs')
        report.update(trainable_parameters=inventory['trainable_parameters'], adapter_parameters=inventory['adapter_parameters'])
        before = fresh.teacher_hashes(model)
        if before['base_sha256'] != artifact['identity']['frozen_base_sha256']:
            raise ValueError('Loaded original base differs from E106 training identity')
        grammars = {row['id']: SubtractFirstScaffold(tokenizer, row['expression']) for row in rows}
        if any(grammar.identity() != preflight_grammars[key].identity() for key, grammar in grammars.items()):
            raise ValueError('Loaded tokenizer differs from cached CPU preflight')
        report['scaffolds'] = {key: grammar.identity() for key, grammar in grammars.items()}
        report['gpu'], report['torch'] = torch.cuda.get_device_name(0), str(torch.__version__)
        torch.cuda.reset_peak_memory_stats()
        set_seed(GENERATION_SEED)
        all_candidates, accepted = [], 0
        for start in range(0, len(rows), 4):
            batch = rows[start:start + 4]
            messages = [prompt_for(row) for row in batch]
            prompts = [tokenizer.apply_chat_template(item, tokenize=False, add_generation_prompt=True) for item in messages]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to(model.device)
            length = inputs['input_ids'].shape[1]
            with torch.inference_mode():
                generated = model.generate(**inputs, do_sample=True, temperature=.8, top_p=1.0, top_k=None,
                    num_beams=1, num_return_sequences=8, max_new_tokens=128, use_cache=True,
                    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                    prefix_allowed_tokens_fn=arithmetic.scaffold_callback([grammars[row['id']] for row in batch], length))
            tails = generated[:, length:].tolist()
            texts = tokenizer.batch_decode(tails, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if len(tails) != 8 * len(batch) or len(texts) != len(tails):
                raise ValueError('Unexpected generation group size')
            for index, row in enumerate(batch):
                part = slice(index * 8, (index + 1) * 8)
                candidates = [candidate(row, text, tokens, grammars[row['id']])
                    for text, tokens in zip(texts[part], tails[part], strict=True)]
                eligible = [item for item in candidates if item['eligible_for_student']]
                selected = min(eligible, key=lambda item: item['new_tokens']) if eligible else None
                accepted += selected is not None
                all_candidates.extend(candidates)
                append_jsonl(raw_path, {'id': row['id'], 'expression': row['expression'], 'answer': row['answer'],
                    'condition': 'unhinted', 'prompt_messages': messages[index], 'prompt': prompts[index], 'candidates': candidates})
                append_jsonl(output, {'id': row['id'], 'expression': row['expression'], 'answer': row['answer'],
                    'completions': [item['completion'] for item in candidates], 'selected': selected['completion'] if selected else None,
                    'selected_condition': 'unhinted' if selected else None, 'selected_independently_verified': selected is not None})
            print(f'unhinted: {min(start + 4, len(rows))}/{len(rows)} original TRAIN questions', flush=True)
        after = fresh.teacher_hashes(model)
        if (before != after or sources != {name: file_hash(root / name) for name in source_names}
                or adapter_files != {name: file_hash(adapter / name) for name in adapter_files}):
            raise ValueError('Frozen teacher/source changed during subtract-first pilot')
        parameter_inventory(model, config['lora'], training=False)
        report.update(conditions={'unhinted': {**condition_counts(all_candidates), 'questions': len(rows),
            'questions_with_eligible_trace': accepted, 'generation_seed': GENERATION_SEED}},
            accepted_working_questions=accepted, passes_predeclared_full_collection_gate=accepted >= GATE)
        status = 'complete'
    except BaseException as exc:
        report['error'] = type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        if model is not None:
            torch.cuda.synchronize()
            if after is None:
                try:
                    after = fresh.teacher_hashes(model)
                except Exception as exc:
                    report['tensor_verification_error'] = type(exc).__name__ + ': ' + str(exc)
            report['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
        report.update(status=status, seconds=time.monotonic() - started, frozen_teacher_before=before,
            frozen_teacher_after=after, all_base_and_lora_tensors_unchanged=before is not None and before == after,
            traces_sha256=file_hash(output), candidates_sha256=file_hash(raw_path))
        with manifest_path.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--scope', choices=('pilot', 'full'), default='pilot')
    args = parser.parse_args()
    print(json.dumps(mine(Path(__file__).resolve().parents[1], load(args.config), args.adapter, args.output,
                          args.preflight_only, args.scope), indent=2))
