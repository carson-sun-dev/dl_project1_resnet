"""TRAIN-only own-model arithmetic traces for precedence and parenthesized forms.

Scaffolds copy original operand strings or prior sampled result strings only.
Every result and its optional minus sign remain model choices. A separate TRAIN
verifier accepts/rejects claims without emitting corrected targets or new rows.
Submission inference remains unconstrained, single greedy, and fixed-prompt.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from grpo_project.compliance import parameter_inventory
from grpo_project.config import MODEL, REVISION, config_hash, load
from grpo_project.data import CSV_HASHES, read_official, training_rows
from grpo_project.reward import INVALID, parse_answer
from grpo_project.tracking import append_jsonl
from grpo_project.utils import file_hash, json_hash, read_json

if __package__:
    from . import mine_column_scratchpad as column
    from . import mine_fresh_columns as fresh
    from . import mine_scaffolded_arithmetic as arithmetic
else:
    import mine_column_scratchpad as column
    import mine_fresh_columns as fresh
    import mine_scaffolded_arithmetic as arithmetic

FORMS = ("medium_precedence", "hard_parenthesized")
SAMPLE_SEED = 843
CONDITIONS = ("unhinted", "train_answer_hinted")
WIDTHS = (4, 4, 4)
DEFINITIONS = {
    "medium_precedence": ("{b} * {c} = {P}", "{a} + {P} = {R}", "FINAL: {F}"),
    "hard_parenthesized": ("{a} - {b} = {D}", "{D} * {c} = {R}", "FINAL: {F}"),
}
FLAGS = ("grammar_valid", "bindings_valid", "step_1_correct", "step_2_correct",
         "all_claimed_steps_valid", "final_correct", "final_matches_result", "independently_verified")
_LOADED_HELPERS = {Path(module.__file__).name: file_hash(module.__file__) for module in (column, fresh, arithmetic)}


def operands(expression):
    if not isinstance(expression, str):
        raise ValueError("Other-form scaffold requires an original expression string")
    text = expression.strip()
    for form, pattern in (
            ("medium_precedence", r"([0-9]{1,2})\s*\+\s*([0-9]{1,2})\s*\*\s*([0-9]{1,2})"),
            ("hard_parenthesized", r"\(\s*([0-9]{1,2})\s*-\s*([0-9]{1,2})\s*\)\s*\*\s*([0-9]{1,2})")):
        match = re.fullmatch(pattern, text)
        if match:
            return form, *match.groups()
    raise ValueError("Only original a+b*c and (a-b)*c expressions are supported")


def collection_rows(root, config, scope):
    if scope not in ("pilot", "full"):
        raise ValueError("Collection scope must be pilot or full")
    root = Path(root)
    config = fresh.fresh_config(root, config)
    manifest_path = root / column.HOLDOUT["path"]
    if file_hash(manifest_path) != column.HOLDOUT["sha256"]:
        raise ValueError("v3 TRAIN holdout hash differs")
    rows = read_official(root, "train")
    heldout = column.verify_manifest(rows, read_json(manifest_path))
    fit = training_rows(root, config)
    if len(fit) != 1440 or {row["id"] for row in fit} != {row["id"] for row in rows} - heldout:
        raise ValueError("Collection requires exactly the 1440 original v3 FIT rows")
    selected = []
    for form in FORMS:
        group = [row for row in fit if column.shape_of(row) == form]
        if len(group) != 240:
            raise ValueError("Expected exactly 240 original v3 FIT rows per collection form")
        ranked = sorted(group, key=lambda row: hashlib.sha256(
            f"{SAMPLE_SEED}\n{row['expression']}".encode()).hexdigest())
        selected.extend(ranked[:16] if scope == "pilot" else ranked)
    return selected


class OtherFormsScaffold:
    """Stateless copied-context FSM. No arithmetic or labels enter this class."""
    def __init__(self, tokenizer, expression):
        self.form, self.a, self.b, self.c = operands(expression)
        self.signed = (self.form == "hard_parenthesized", True, True)
        self.digits = {}
        for digit in "0123456789":
            encoded = tokenizer.encode(digit, add_special_tokens=False)
            if (len(encoded) != 1 or tokenizer.decode(encoded, skip_special_tokens=False,
                    clean_up_tokenization_spaces=False) != digit):
                raise ValueError("Each result digit must have one exact tokenizer token")
            self.digits[digit] = encoded[0]
        if len(set(self.digits.values())) != 10:
            raise ValueError("Result digit token IDs must be unique")
        self.reverse_digits = {token: digit for digit, token in self.digits.items()}
        self.digit_ids, self.zero = tuple(self.digits.values()), self.digits["0"]
        minus = tokenizer.encode("-", add_special_tokens=False)
        if (len(minus) != 1 or minus[0] in self.digit_ids or tokenizer.decode(minus,
                skip_special_tokens=False, clean_up_tokenization_spaces=False) != "-"):
            raise ValueError("A model-chosen minus sign must have one exact separate token")
        self.minus = minus[0]
        self.syntax = {}
        for text in (" * ", " + ", " - ", " = ", "\n", "\nFINAL: "):
            tokens = tuple(tokenizer.encode(text, add_special_tokens=False))
            if (not tokens or set(tokens) & set(self.digit_ids) or tokenizer.decode(list(tokens),
                    skip_special_tokens=False, clean_up_tokenization_spaces=False) != text):
                raise ValueError("Scaffold punctuation must tokenize exactly and separately from digits")
            self.syntax[text] = tokens
        self.eos, self.pad = tokenizer.eos_token_id, tokenizer.pad_token_id
        content = {*self.digit_ids, self.minus, *(token for chunk in self.syntax.values() for token in chunk)}
        if self.eos is None or self.eos in content or self.pad in content:
            raise ValueError("EOS/padding must be distinct from scaffold content")
        longest = [("-" if signed else "") + "9" * width for signed, width in zip(self.signed, WIDTHS, strict=True)]
        self.maximum_tokens = sum(len(self.literal(field, longest[:field])) for field in range(3)) + sum(WIDTHS) + sum(self.signed) + 1
        if self.maximum_tokens > 128:
            raise ValueError("Every scaffold must fit the 128-token collection cap")

    def number(self, raw):
        return tuple(self.minus if char == "-" else self.digits[char] for char in raw)

    def literal(self, field, values):
        number, syntax = self.number, self.syntax
        if field == 0:
            if self.form == "medium_precedence":
                return number(self.b) + syntax[" * "] + number(self.c) + syntax[" = "]
            return number(self.a) + syntax[" - "] + number(self.b) + syntax[" = "]
        if field == 1:
            if self.form == "medium_precedence":
                return syntax["\n"] + number(self.a) + syntax[" + "] + number(values[0]) + syntax[" = "]
            return syntax["\n"] + number(values[0]) + syntax[" * "] + number(self.c) + syntax[" = "]
        if field == 2:
            return syntax["\nFINAL: "]
        raise ValueError("Unknown scaffold field")

    def allowed(self, generated):
        tokens, position, values = list(generated), 0, []
        for field, width in enumerate(WIDTHS):
            for expected in self.literal(field, values):
                if position == len(tokens):
                    return [expected]
                if tokens[position] != expected:
                    raise ValueError("Prefix violates a copied arithmetic-context literal")
                position += 1
            negative = position < len(tokens) and tokens[position] == self.minus
            if negative:
                if not self.signed[field]:
                    raise ValueError("Unsigned product cannot begin with a minus sign")
                position += 1
            if position == len(tokens):
                if negative:
                    return [token for token in self.digit_ids if token != self.zero]
                return [*self.digit_ids, *([self.minus] if self.signed[field] else [])]
            digits = []
            while position < len(tokens) and tokens[position] in self.reverse_digits:
                if (len(digits) >= width or digits and digits[0] == self.zero
                        or negative and not digits and tokens[position] == self.zero):
                    raise ValueError("Prefix violates result width, leading-zero, or negative-zero syntax")
                digits.append(tokens[position])
                position += 1
            if not digits:
                raise ValueError("Scaffold requires a model-chosen result digit")
            values.append(("-" if negative else "") + "".join(self.reverse_digits[token] for token in digits))
            delimiter = self.literal(field + 1, values)[0] if field < 2 else self.eos
            if position == len(tokens):
                return ([delimiter] if digits[0] == self.zero or len(digits) == width
                        else [*self.digit_ids, delimiter])
            if field == 2:
                if tokens[position] != self.eos or any(token not in (self.eos, self.pad) for token in tokens[position + 1:]):
                    raise ValueError("Only EOS and finished-sequence padding may follow the final integer")
                return [self.eos]
        raise ValueError("Unreachable scaffold state")

    def complete(self, generated):
        tokens = list(generated)
        return self.eos in tokens and self.allowed(tokens) == [self.eos]

    def identity(self):
        return {"form": self.form, "definition": DEFINITIONS[self.form],
                "copied_original_operands": {"a": self.a, "b": self.b, "c": self.c},
                "digit_token_ids": self.digits, "minus_token_id": self.minus, "signed_result_fields": self.signed,
                "punctuation_token_ids": self.syntax, "result_max_magnitude_digits": WIDTHS,
                "maximum_tokens_including_eos": self.maximum_tokens, "eos_token_id": self.eos, "pad_token_id": self.pad,
                "computed_result_values_forced": False, "label_available_to_grammar": False}


def prompt_for(row, condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown other-form collection condition")
    form, _, _, _ = operands(row["expression"])
    instruction = ("Multiply the last two numbers, then add the original first number." if form == "medium_precedence"
                   else "Subtract inside the parentheses, then multiply that result by the original last number.")
    prompt = ("Calculate " + row["expression"] + ". " + instruction
              + " Output the two scaffolded arithmetic lines followed by FINAL: integer. Use plain text only.")
    if condition == "train_answer_hinted":
        prompt += ("\nProvided original TRAIN answer, for training collection only: " + row["answer"]
                   + ". Derive every intermediate rather than copying the endpoint.")
    return [{"role": "user", "content": prompt}]


def verify_trace(row, text):
    """TRAIN-only checks return flags, never computed answers or corrections."""
    form, a, b, c = operands(row["expression"])
    if row["difficulty"] != ("medium" if form == "medium_precedence" else "hard"):
        raise ValueError("Original TRAIN difficulty disagrees with the scaffold form")
    final = parse_answer(text)
    result = dict.fromkeys(FLAGS, False)
    result["final_correct"] = final != INVALID and final == int(row["answer"])
    lines, values = text.strip().splitlines(), []
    if len(lines) != 3:
        return result
    for field, width in enumerate(WIDTHS):
        if field == 0:
            left = f"{b} * {c} = " if form == "medium_precedence" else f"{a} - {b} = "
        elif field == 1:
            left = f"{a} + {values[0]} = " if form == "medium_precedence" else f"{values[0]} * {c} = "
        else:
            left = "FINAL: "
        signed = form == "hard_parenthesized" or field > 0
        number = rf"(0|{'-?' if signed else ''}[1-9][0-9]{{0,{width - 1}}})"
        match = re.fullmatch(re.escape(left) + number, lines[field].strip())
        if match is None:
            return result
        values.append(match[1])
    result["grammar_valid"] = result["bindings_valid"] = True
    intermediate, remainder, final_claim = map(int, values)
    if form == "medium_precedence":
        first, second = intermediate == int(b) * int(c), remainder == int(a) + intermediate
    else:
        first, second = intermediate == int(a) - int(b), remainder == intermediate * int(c)
    result.update(step_1_correct=first, step_2_correct=second, all_claimed_steps_valid=first and second,
                  final_matches_result=final_claim == remainder and final == remainder)
    result["independently_verified"] = first and second and result["final_correct"] and result["final_matches_result"]
    return result


def candidate(row, text, tokens, grammar):
    tokens = list(tokens)
    if grammar.eos in tokens:
        tokens = tokens[:tokens.index(grammar.eos) + 1]
    verification = verify_trace(row, text)
    complete = grammar.complete(tokens)
    return {"completion": text, "token_ids": tokens, "new_tokens": len(tokens), "at_training_cap": len(tokens) >= 128,
            "grammar_complete": complete, "verification": verification,
            "eligible_for_student": complete and verification["independently_verified"] and len(tokens) <= 128}


def condition_counts(candidates):
    return {"candidates": len(candidates), **{key: sum(c["verification"][key] for c in candidates) for key in FLAGS},
            "grammar_complete": sum(c["grammar_complete"] for c in candidates),
            "eligible_at_128_tokens": sum(c["eligible_for_student"] for c in candidates)}


def mine(root, config, adapter, output, scope="pilot", condition="unhinted"):
    import torch
    from transformers import set_seed
    from grpo_project.modeling import load_base
    from grpo_project.predict import load_adapter

    if condition not in CONDITIONS:
        raise ValueError("Unknown collection condition")
    root = Path(root).resolve()
    adapter, output = (root / adapter).resolve(), (root / output).resolve()
    config = fresh.fresh_config(root, config)
    artifact = fresh.teacher_artifact(root, config, adapter)
    identity = artifact.get("identity", {})
    if (identity.get("config") != config or identity.get("config_hash") != config_hash(config)
            or identity.get("data", {}).get("train.csv") != CSV_HASHES["train.csv"]
            or "warm_start_sha256" in identity or not identity.get("frozen_base_sha256")):
        raise ValueError("Other-form teacher requires the complete fresh E106 training identity")
    if not output.is_relative_to(root) or output.suffix != ".jsonl":
        raise ValueError("Use a new Project 2 .jsonl output")
    raw_path, manifest_path, snapshots = output.with_suffix(".candidates.jsonl"), output.with_suffix(".manifest.json"), output.with_suffix(".sources")
    if any(path.exists() for path in (output, raw_path, manifest_path, snapshots)):
        raise FileExistsError("Other-form collection outputs already exist; never overwrite")
    rows = collection_rows(root, config, scope)
    source_names = ["scripts/mine_scaffolded_other_forms.py", "scripts/mine_scaffolded_arithmetic.py",
                    "scripts/mine_fresh_columns.py", "scripts/mine_column_scratchpad.py", "scripts/build_fresh_research_split.py",
                    "src/grpo_project/config.py", "src/grpo_project/data.py", "src/grpo_project/modeling.py",
                    "src/grpo_project/predict.py", "src/grpo_project/compliance.py", "src/grpo_project/reward.py",
                    "src/grpo_project/tracking.py", "src/grpo_project/utils.py"]
    sources = {name: file_hash(root / name) for name in source_names}
    if any(sources["scripts/" + name] != digest for name, digest in _LOADED_HELPERS.items()):
        raise ValueError("Imported helper differs from its frozen source")
    adapter_files = {name: file_hash(adapter / name) for name in ("artifact.json", "adapter_model.safetensors", "adapter_config.json")}
    output.parent.mkdir(parents=True, exist_ok=True)
    for path in (output, raw_path):
        with path.open("x", encoding="utf-8"):
            pass
    for name in source_names + [column.HOLDOUT["path"]]:
        target = snapshots / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    (snapshots / "teacher_artifact.json").write_bytes((adapter / "artifact.json").read_bytes())
    model, before, after, status = None, None, None, "failed"
    started = time.monotonic()
    report = {"model": MODEL, "revision": REVISION, "teacher": "fresh E106 SFT-only", "config": config,
              "config_hash": config_hash(config), "adapter": adapter.relative_to(root).as_posix(),
              "adapter_files": adapter_files, "teacher_identity_sha256": json_hash(identity),
              "data": {"train.csv": CSV_HASHES["train.csv"]}, "train_holdout": column.HOLDOUT,
              "scope": scope, "sample_seed": SAMPLE_SEED, "ids": [row["id"] for row in rows], "sources": sources,
              "group_size": 8, "temperature": 0.8, "max_new_tokens": 128, "batch_questions": 4,
              "condition": condition, "generation_seed": config["seed"] + CONDITIONS.index(condition),
              "scaffold_definitions": DEFINITIONS, "result_max_magnitude_digits": WIDTHS,
              "constraint_scope": "TRAIN-only copied LHS operands/prior own claims; every result/sign is model-chosen",
              "verifier_scope": "Separate accept/reject of own TRAIN traces; no corrected targets or additional rows",
              "submission_inference": "Unchanged unconstrained native single greedy completion", "forms": {}}
    try:
        model, tokenizer, _ = load_base(config)
        model = load_adapter(model, config, adapter)
        model.eval()
        inventory = parameter_inventory(model, config["lora"], training=False)
        report.update(trainable_parameters=inventory["trainable_parameters"], adapter_parameters=inventory["adapter_parameters"])
        before = fresh.teacher_hashes(model)
        if before["base_sha256"] != identity["frozen_base_sha256"]:
            raise ValueError("Loaded original base differs from E106 training identity")
        grammars = {row["id"]: OtherFormsScaffold(tokenizer, row["expression"]) for row in rows}
        report["scaffolds"] = {key: grammar.identity() for key, grammar in grammars.items()}
        report["gpu"], report["torch"] = torch.cuda.get_device_name(0), str(torch.__version__)
        torch.cuda.reset_peak_memory_stats()
        set_seed(report["generation_seed"])
        accepted = 0
        for form in FORMS:
            form_rows = [row for row in rows if column.shape_of(row) == form]
            all_candidates, eligible_questions = [], 0
            for start in range(0, len(form_rows), 4):
                batch = form_rows[start:start + 4]
                prompts = [tokenizer.apply_chat_template(prompt_for(row, condition), tokenize=False,
                           add_generation_prompt=True) for row in batch]
                inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
                prompt_length = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    generated = model.generate(**inputs, do_sample=True, temperature=0.8, top_p=1.0, top_k=None,
                        num_beams=1, num_return_sequences=8, max_new_tokens=128,
                        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, use_cache=True,
                        prefix_allowed_tokens_fn=arithmetic.scaffold_callback([grammars[row["id"]] for row in batch], prompt_length))
                tails = generated[:, prompt_length:].tolist()
                texts = tokenizer.batch_decode(tails, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                if len(tails) != 8 * len(batch) or len(texts) != len(tails):
                    raise ValueError("Unexpected generation group size")
                for index, row in enumerate(batch):
                    candidates = [candidate(row, text, tokens, grammars[row["id"]])
                                  for text, tokens in zip(texts[index * 8:(index + 1) * 8],
                                                         tails[index * 8:(index + 1) * 8], strict=True)]
                    eligible = [c for c in candidates if c["eligible_for_student"]]
                    selected = min(eligible, key=lambda c: c["new_tokens"]) if eligible else None
                    eligible_questions += selected is not None
                    accepted += selected is not None
                    all_candidates.extend(candidates)
                    append_jsonl(raw_path, {"id": row["id"], "expression": row["expression"], "answer": row["answer"],
                                           "form": form, "condition": condition, "prompt": prompts[index], "candidates": candidates})
                    append_jsonl(output, {"id": row["id"], "expression": row["expression"], "answer": row["answer"],
                        "completions": [c["completion"] for c in candidates], "selected": selected["completion"] if selected else None,
                        "selected_condition": condition if selected else None, "selected_independently_verified": selected is not None})
                print(f"{form}/{condition}: {min(start + 4, len(form_rows))}/{len(form_rows)} original TRAIN questions", flush=True)
            report["forms"][form] = {**condition_counts(all_candidates), "questions": len(form_rows),
                "questions_with_eligible_trace": eligible_questions,
                "step_operations": ("multiply", "add") if form == "medium_precedence" else ("subtract", "multiply")}
        after = fresh.teacher_hashes(model)
        if (before != after or sources != {name: file_hash(root / name) for name in source_names}
                or adapter_files != {name: file_hash(adapter / name) for name in adapter_files}):
            raise ValueError("Frozen teacher/source changed during other-form collection")
        parameter_inventory(model, config["lora"], training=False)
        report["accepted_working_questions"] = accepted
        status = "complete"
    except BaseException as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        if model is not None:
            torch.cuda.synchronize()
            if after is None:
                try:
                    after = fresh.teacher_hashes(model)
                except Exception as exc:
                    report["tensor_verification_error"] = type(exc).__name__ + ": " + str(exc)
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        report.update(status=status, seconds=time.monotonic() - started, frozen_teacher_before=before,
                      frozen_teacher_after=after, all_base_and_lora_tensors_unchanged=before is not None and before == after,
                      traces_sha256=file_hash(output), candidates_sha256=file_hash(raw_path))
        with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--condition", choices=CONDITIONS, default="unhinted")
    args = parser.parse_args()
    print(json.dumps(mine(Path(__file__).resolve().parents[1], load(args.config), args.adapter, args.output,
                          args.scope, args.condition), indent=2))
