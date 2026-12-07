"""One TRAIN-only four-single-digit/Horner pilot with the frozen own E121.

Copied digit/prior-claim contexts constrain syntax only. Every result is sampled
from E121; a separate Boolean TRAIN checker rejects wrong own arithmetic. No
new questions, corrected targets, or inference-time calculator is introduced.
"""
import argparse
import json
import re
import time
from pathlib import Path

from grpo_project.compliance import parameter_inventory
from grpo_project.config import MODEL, REVISION, config_hash, load
from grpo_project.data import CSV_HASHES
from grpo_project.reward import INVALID, parse_answer
from grpo_project.tracking import append_jsonl
from grpo_project.utils import file_hash, json_hash, read_json, run_lock

if __package__:
    from . import mine_subtract_first as template
    from . import assay_conditional_signal as certified
else:
    import mine_subtract_first as template
    import assay_conditional_signal as certified

arithmetic, fresh, column = template.arithmetic, template.fresh, template.column
WIDTHS = (2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4)
STEP_FLAGS = tuple('step_' + name + '_correct' for name in 'xyzwhstkmr')
DEFINITION = ('{a_tens} * {b_tens} = {X}', '{a_tens} * {b_units} = {Y}',
    '{a_units} * {b_tens} = {Z}', '{a_units} * {b_units} = {W}', '{Y} + {Z} = {H}',
    '10 * {X} = {S}', '{S} + {H} = {T}', '10 * {T} = {K}', '{K} + {W} = {M}',
    '{M} - {c} = {R}', 'FINAL: {F}')
GENERATION_SEED, GATE = 841, 12
PREREG = 'experiments/four_fact_horner_screen.json'
PREREG_SHA256 = '30f2c5480dd9ade650dc16bad5faaa387ebee7dea6c0356c95c7e73c997adf5e'
_LOADED_HELPERS = {Path(module.__file__).name: file_hash(module.__file__)
                   for module in (template, certified, arithmetic, fresh, column)}


def operands(expression):
    if not isinstance(expression, str):
        raise ValueError('Four-fact scaffold requires the original expression string')
    match = re.fullmatch(r'([0-9]{2})\s*\*\s*([0-9]{2})\s*-\s*([0-9]{1,2})', expression.strip())
    if match is None:
        raise ValueError('Four-fact scaffold requires original two-digit a*b-c factors')
    return match.groups()


def copied_equation(field, values, a, b, c):
    """Static field indices select original digits or earlier model strings."""
    if field < 4:
        return a[field // 2], ' * ', b[field % 2]
    left, operation, right = {
        4: (1, ' + ', 2), 5: ('10', ' * ', 0), 6: (5, ' + ', 4),
        7: ('10', ' * ', 6), 8: (7, ' + ', 3), 9: (8, ' - ', c),
    }[field]
    return (values[left] if type(left) is int else left, operation,
            values[right] if type(right) is int else right)


class FourFactScaffold(arithmetic.ArithmeticScaffold):
    """Stateless copied-context grammar; no arithmetic or labels in decoding."""
    def __init__(self, tokenizer, expression):
        operands(expression)
        super().__init__(tokenizer, expression)
        longest = ['9' * width for width in WIDTHS]
        self.maximum_tokens = (sum(len(self.literal(field, longest[:field])) for field in range(11))
                               + sum(WIDTHS) + 1)
        if self.maximum_tokens > 128:
            raise ValueError('Every four-fact/Horner scaffold must fit128 tokens including EOS')

    def literal(self, field, values):
        number, syntax = self.number, self.syntax
        newline = () if field == 0 else syntax['\n']
        if field == 10:
            return syntax['\nFINAL: ']
        left, operation, right = copied_equation(field, values, self.a, self.b, self.c)
        return newline + number(left) + syntax[operation] + number(right) + syntax[' = ']

    def allowed(self, generated):
        tokens, position, values = list(generated), 0, []
        for field, width in enumerate(WIDTHS):
            for expected in self.literal(field, values):
                if position == len(tokens):
                    return [expected]
                if tokens[position] != expected:
                    raise ValueError('Prefix violates a copied arithmetic-context literal')
                position += 1
            digits = []
            while position < len(tokens) and tokens[position] in self.reverse_digits:
                if len(digits) >= width or digits and digits[0] == self.zero:
                    raise ValueError('Prefix violates result width or canonical leading-zero syntax')
                digits.append(tokens[position])
                position += 1
            if not digits:
                if position == len(tokens):
                    return list(self.digit_ids)
                raise ValueError('Scaffold requires a model-chosen unsigned result digit')
            values.append(''.join(self.reverse_digits[token] for token in digits))
            delimiter = self.literal(field + 1, values)[0] if field < 10 else self.eos
            if position == len(tokens):
                return ([delimiter] if digits[0] == self.zero or len(digits) == width
                        else [*self.digit_ids, delimiter])
            if field == 10:
                if tokens[position] != self.eos or any(token not in (self.eos, self.pad) for token in tokens[position + 1:]):
                    raise ValueError('Only EOS and finished-sequence padding may follow the final integer')
                return [self.eos]
        raise ValueError('Unreachable four-fact scaffold state')

    def identity(self):
        return {'definition': DEFINITION, 'copied_original_operands': {'a': self.a, 'b': self.b, 'c': self.c},
                'digit_token_ids': self.digits, 'punctuation_token_ids': self.syntax,
                'result_max_digits': WIDTHS, 'unsigned_result_fields': True,
                'maximum_tokens_including_eos': self.maximum_tokens, 'eos_token_id': self.eos, 'pad_token_id': self.pad,
                'computed_result_values_forced': False, 'label_available_to_grammar': False}


def prompt_for(row):
    operands(row['expression'])
    return [{'role': 'user', 'content': ('Calculate ' + row['expression'] + '. Use plain arithmetic, one equation per line. '
        'Split each factor into its tens digit and units digit. Compute four single-digit products in this order: '
        'tens times tens, tens times units, units times tens, units times units. Add the middle two products. '
        'Multiply the first product by 10, then add that middle sum. Multiply this result by 10, '
        'then add the fourth product. Subtract the original last number. '
        'Output these ten arithmetic lines followed by FINAL: integer, without prose.')}]


def verify_trace(row, text):
    """TRAIN-only Boolean checks; expected numeric values are never returned."""
    a, b, c = operands(row['expression'])
    if row['difficulty'] != 'hard':
        raise ValueError('Four-fact verifier accepts original hard-mixed TRAIN rows only')
    final = parse_answer(text)
    result = {'grammar_valid': False, 'bindings_valid': False, **dict.fromkeys(STEP_FLAGS, False),
              'all_claimed_steps_valid': False, 'final_correct': final != INVALID and final == int(row['answer']),
              'final_matches_result': False, 'independently_verified': False}
    lines, values = text.strip().splitlines(), []
    if len(lines) != 11:
        return result
    for field, width in enumerate(WIDTHS):
        if field == 10:
            left = 'FINAL: '
        else:
            lhs, operation, rhs = copied_equation(field, values, a, b, c)
            left = lhs + operation + rhs + ' = '
        match = re.fullmatch(re.escape(left) + rf'(0|[1-9][0-9]{{0,{width - 1}}})', lines[field].strip())
        if match is None:
            return result
        values.append(match[1])
    result['grammar_valid'] = result['bindings_valid'] = True
    x, y, z, w, cross, scaled, combined, shifted, product, remainder, final_claim = map(int, values)
    checks = (x == int(a[0]) * int(b[0]), y == int(a[0]) * int(b[1]),
              z == int(a[1]) * int(b[0]), w == int(a[1]) * int(b[1]), cross == y + z,
              scaled == 10 * x, combined == scaled + cross, shifted == 10 * combined,
              product == shifted + w, remainder == product - int(c))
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
    grammars = {row['id']: FourFactScaffold(tokenizer, row['expression']) for row in rows}
    return tokenizer, grammars, {'completed_before_gpu_model_loading': True, 'cached_tokenizer_only': True,
        'maximum_tokens_including_eos': max(grammar.maximum_tokens for grammar in grammars.values())}


def teacher_config(root, config):
    expected_path = Path(root) / certified.CONFIG
    if file_hash(expected_path) != certified.CONFIG_SHA256 or config != load(expected_path):
        raise ValueError('Four-fact pilot requires the exact frozen E121 configuration')
    return config


def pilot_protocol(root, rows):
    path = Path(root) / PREREG
    if file_hash(path) != PREREG_SHA256:
        raise ValueError('Frozen four-fact pilot preregistration differs')
    prereg = read_json(path)
    if prereg['data']['ids'] != [row['id'] for row in rows] or len(rows) != 16:
        raise ValueError('Pilot questions differ from the preregistered original16 FIT rows')
    return prereg


def mine(root, config, adapter, output, preflight_only=False):
    root = Path(root).resolve()
    config = teacher_config(root, config)
    rows = arithmetic.collection_rows(root, config)
    prereg = pilot_protocol(root, rows)
    _, preflight_grammars, preflight = cpu_preflight(root, rows)
    if preflight_only:
        return {'status': 'cpu_preflight_only', 'cpu_preflight': preflight, 'ids': [row['id'] for row in rows],
                'sample_seed': column.SAMPLE_SEED, 'generation_seed': GENERATION_SEED, 'full_collection_gate_questions': GATE,
                'preregistration_sha256': PREREG_SHA256}
    adapter, output = (root / adapter).resolve(), (root / output).resolve()
    if not adapter.is_relative_to(root) or not output.is_relative_to(root) or output.suffix != '.jsonl':
        raise ValueError('Use a frozen Project2 adapter and a new Project2 .jsonl output')
    if output.relative_to(root).as_posix() != prereg['output']:
        raise ValueError('Use the preregistered D14 output path')
    with run_lock(output.with_suffix('.run.lock')):
        return _mine_locked(root, config, adapter, output, rows, preflight_grammars, preflight)


def _mine_locked(root, config, adapter, output, rows, preflight_grammars, preflight):
    import torch
    from transformers import set_seed
    from grpo_project.modeling import load_base
    from grpo_project.predict import load_adapter

    artifact = certified.teacher_artifact(root, config, adapter)
    raw_path, manifest_path, snapshots = output.with_suffix('.candidates.jsonl'), output.with_suffix('.manifest.json'), output.with_suffix('.sources')
    if any(path.exists() for path in (output, raw_path, manifest_path, snapshots)):
        raise FileExistsError('Four-fact pilot outputs already exist; never overwrite')
    source_names = ['scripts/mine_four_fact_horner.py', 'scripts/mine_subtract_first.py', 'scripts/assay_conditional_signal.py',
        'scripts/mine_scaffolded_arithmetic.py', 'scripts/mine_fresh_columns.py', 'scripts/mine_column_scratchpad.py',
        'scripts/build_fresh_research_split.py', 'scripts/collect_v4_confirmation.py', 'scripts/confirmation_inputs.py',
        certified.CONFIG, column.HOLDOUT['path'], PREREG,
        *('src/grpo_project/' + path.name for path in (root / 'src/grpo_project').glob('*.py'))]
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
    report = {'model': MODEL, 'revision': REVISION, 'teacher': 'frozen fresh E121 SFT-only', 'config': config,
        'config_hash': config_hash(config), 'adapter': adapter.relative_to(root).as_posix(), 'adapter_files': adapter_files,
        'adapter_sha256': artifact['adapter_sha256'], 'teacher_identity_sha256': json_hash(artifact['identity']),
        'data': {'train.csv': CSV_HASHES['train.csv']}, 'train_holdout': column.HOLDOUT,
        'sample_seed': column.SAMPLE_SEED, 'generation_seed': GENERATION_SEED,
        'ids': [row['id'] for row in rows], 'sources': sources, 'cpu_preflight': preflight,
        'preregistration_sha256': PREREG_SHA256,
        'condition': 'unhinted', 'group_size': 8, 'temperature': .8, 'max_new_tokens': 128, 'batch_questions': 4,
        'teacher_native_inference_prompt': config['inference']['prompt'],
        'collection_prompt_id': 'four_fact_horner_collection_v1', 'collection_prompt_override': True,
        'collection_prompt_policy': 'One fixed TRAIN-only prompt; exact messages/rendered prompt saved per question. Frozen E121 config/artifact unchanged.',
        'scaffold_definition': DEFINITION, 'result_max_digits': WIDTHS,
        'hypothesis': 'Four single-digit facts plus a Horner chain avoid two-digit partial multiplication and signed carry states.',
        'unsigned_scope': 'Fixed two-two-digit-factor TRAIN form; no result values depend on the supplied label in the grammar.',
        'full_collection_gate_questions': GATE, 'gate_scope': 'Pilot trace yield only; no full collection/student or prompt sweep.',
        'constraint_scope': 'Copy original digit strings/prior MODELclaims only; every RHS and FINAL is model-chosen.',
        'verifier_scope': 'TRAIN-only Boolean accept/reject; no corrected numerical targets/new problems.',
        'submission_inference': 'No candidate/inference prompt changed; future inference remains one unconstrained greedy completion.'}
    try:
        model, tokenizer, _ = load_base(config)
        model = load_adapter(model, config, adapter)
        model.eval()
        inventory = parameter_inventory(model, config['lora'], training=False)
        if inventory['adapter_parameters'] != 955392:
            raise ValueError('Loaded frozen E121 actual LoRA count differs')
        report.update(trainable_parameters=inventory['trainable_parameters'], adapter_parameters=inventory['adapter_parameters'])
        before = fresh.teacher_hashes(model)
        if before['base_sha256'] != artifact['identity']['frozen_base_sha256']:
            raise ValueError('Loaded original base differs from E121 training identity')
        grammars = {row['id']: FourFactScaffold(tokenizer, row['expression']) for row in rows}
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
            raise ValueError('Frozen teacher/source changed during four-fact pilot')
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
    args = parser.parse_args()
    print(json.dumps(mine(Path(__file__).resolve().parents[1], load(args.config), args.adapter, args.output,
                          args.preflight_only), indent=2))
