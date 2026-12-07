"""TRAIN-only collection with copied arithmetic contexts and model-chosen results.

The grammar copies original operand strings and earlier own-model result strings.
It never computes a result or sees a label. A separate TRAIN-only verifier checks
the generated claims; it emits no corrected working or additional problem rows.
Submission inference stays unconstrained, with one fixed-prompt greedy completion.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from grpo_project.compliance import parameter_inventory
from grpo_project.config import MODEL, REVISION, config_hash, load
from grpo_project.data import CSV_HASHES, training_rows
from grpo_project.reward import INVALID, parse_answer
from grpo_project.tracking import append_jsonl
from grpo_project.utils import file_hash, json_hash

if __package__:
    from . import mine_column_scratchpad as column
    from . import mine_fresh_columns as fresh
else:
    import mine_column_scratchpad as column
    import mine_fresh_columns as fresh

CONDITIONS = ("unhinted", "train_answer_hinted")
WIDTHS = (3, 3, 4, 4, 4, 4)
STEP_FLAGS = tuple("step_" + key + "_correct" for key in "pqsmr")
DEFINITION = ("{b} * {a_tens} = {P}", "{b} * {a_units} = {Q}", "10 * {P} = {S}",
              "{S} + {Q} = {M}", "{M} - {c} = {R}", "FINAL: {F}")
_LOADED_HELPERS = {Path(module.__file__).name: file_hash(module.__file__) for module in (column, fresh)}


def operands(expression):
    if not isinstance(expression, str):
        raise ValueError("Scaffold requires an original expression string")
    match = re.fullmatch(r"([0-9]{2})\s*\*\s*([0-9]{1,2})\s*-\s*([0-9]{1,2})", expression.strip())
    if match is None:
        raise ValueError("Scaffold accepts only the original two-digit a*b-c form")
    return match.groups()


class ArithmeticScaffold:
    """Stateless token-prefix FSM: copy strings, constrain syntax, never solve."""
    def __init__(self, tokenizer, expression):
        self.a, self.b, self.c = operands(expression)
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
        self.digit_ids = tuple(self.digits.values())
        self.zero = self.digits["0"]
        self.syntax = {}
        for text in (" * ", " + ", " - ", " = ", "\n", "\nFINAL: "):
            encoded = tuple(tokenizer.encode(text, add_special_tokens=False))
            if (not encoded or set(encoded) & set(self.digit_ids) or tokenizer.decode(list(encoded),
                    skip_special_tokens=False, clean_up_tokenization_spaces=False) != text):
                raise ValueError("Scaffold punctuation must tokenize exactly and separately from result digits")
            self.syntax[text] = encoded
        self.eos, self.pad = tokenizer.eos_token_id, tokenizer.pad_token_id
        content_ids = {*self.digit_ids, *(token for chunk in self.syntax.values() for token in chunk)}
        if self.eos is None or self.eos in content_ids or self.pad in content_ids:
            raise ValueError("EOS/padding must be distinct from scaffold content")
        longest = ["9" * width for width in WIDTHS]
        self.maximum_tokens = sum(len(self.literal(field, longest[:field])) for field in range(6)) + sum(WIDTHS) + 1
        if self.maximum_tokens > 128:
            raise ValueError("Every scaffold must fit the fixed 128-token collection limit")

    def number(self, digits):
        return tuple(self.digits[digit] for digit in digits)

    def literal(self, field, values):
        """Copy input/prior-output strings only; values contain model-chosen RHSs."""
        number, syntax = self.number, self.syntax
        if field == 0:
            return number(self.b) + syntax[" * "] + number(self.a[0]) + syntax[" = "]
        if field == 1:
            return syntax["\n"] + number(self.b) + syntax[" * "] + number(self.a[1]) + syntax[" = "]
        if field == 2:
            return syntax["\n"] + number("10") + syntax[" * "] + number(values[0]) + syntax[" = "]
        if field == 3:
            return syntax["\n"] + number(values[2]) + syntax[" + "] + number(values[1]) + syntax[" = "]
        if field == 4:
            return syntax["\n"] + number(values[3]) + syntax[" - "] + number(self.c) + syntax[" = "]
        if field == 5:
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
            digits = []
            while position < len(tokens) and tokens[position] in self.reverse_digits:
                if len(digits) >= width or (digits and digits[0] == self.zero):
                    raise ValueError("Prefix violates result width or canonical leading-zero syntax")
                digits.append(tokens[position])
                position += 1
            if not digits:
                if position == len(tokens):
                    return list(self.digit_ids)
                raise ValueError("Scaffold requires a model-chosen result digit")
            values.append("".join(self.reverse_digits[token] for token in digits))
            delimiter = self.literal(field + 1, values)[0] if field < 5 else self.eos
            if position == len(tokens):
                return ([delimiter] if digits[0] == self.zero or len(digits) == width
                        else [*self.digit_ids, delimiter])
            if field == 5:
                if tokens[position] != self.eos or any(token not in (self.eos, self.pad) for token in tokens[position + 1:]):
                    raise ValueError("Only EOS and finished-sequence padding may follow the final integer")
                return [self.eos]
        raise ValueError("Unreachable scaffold state")

    def complete(self, generated):
        tokens = list(generated)
        return self.eos in tokens and self.allowed(tokens) == [self.eos]

    def identity(self):
        return {"definition": DEFINITION, "copied_original_operands": {"a": self.a, "b": self.b, "c": self.c},
                "digit_token_ids": self.digits, "punctuation_token_ids": self.syntax,
                "result_max_digits": WIDTHS, "maximum_tokens_including_eos": self.maximum_tokens,
                "eos_token_id": self.eos, "pad_token_id": self.pad,
                "computed_result_values_forced": False, "label_available_to_grammar": False}


def scaffold_callback(grammars, prompt_length, group_size=8):
    if not grammars or type(group_size) is not int or group_size < 1 or type(prompt_length) is not int or prompt_length < 0:
        raise ValueError("Invalid scaffold sampling batch")

    def allowed(batch_id, input_ids):
        if not 0 <= batch_id < len(grammars) * group_size:
            raise ValueError("Expanded sampling index does not match the scaffold batch")
        return grammars[batch_id // group_size].allowed(input_ids.tolist()[prompt_length:])
    return allowed


def prompt_for(row, condition):
    if condition not in CONDITIONS:
        raise ValueError("Unknown scaffolded collection condition")
    operands(row["expression"])
    prompt = ("Calculate " + row["expression"] + ". Use plain arithmetic working. "
              "Multiply the second factor by the tens digit of the first factor, then by its units digit. "
              "Multiply the first partial product by 10, add the second partial product, and subtract "
              "the original last number. Output the five scaffolded arithmetic lines followed by FINAL: integer.")
    if condition == "train_answer_hinted":
        prompt += ("\nProvided original TRAIN answer, for training collection only: " + row["answer"]
                   + ". Derive every intermediate rather than copying the endpoint.")
    return [{"role": "user", "content": prompt}]


def verify_trace(row, text):
    """Separate TRAIN-only accept/reject checks; never return computed answers."""
    a, b, c = operands(row["expression"])
    if row["difficulty"] != "hard":
        raise ValueError("Scaffold verifier accepts original hard-mixed TRAIN rows only")
    final = parse_answer(text)
    result = {"grammar_valid": False, "bindings_valid": False, **dict.fromkeys(STEP_FLAGS, False),
              "all_claimed_steps_valid": False, "final_correct": final != INVALID and final == int(row["answer"]),
              "final_matches_result": False, "independently_verified": False}
    lines, values = text.strip().splitlines(), []
    if len(lines) != 6:
        return result
    for field, width in enumerate(WIDTHS):
        left = (f"{b} * {a[0]} = " if field == 0 else f"{b} * {a[1]} = " if field == 1
                else f"10 * {values[0]} = " if field == 2 else f"{values[2]} + {values[1]} = " if field == 3
                else f"{values[3]} - {c} = " if field == 4 else "FINAL: ")
        match = re.fullmatch(re.escape(left) + rf"(0|[1-9][0-9]{{0,{width - 1}}})", lines[field].strip())
        if match is None:
            return result
        values.append(match[1])
    result["grammar_valid"] = result["bindings_valid"] = True
    p, q, scaled, product, remainder, final_claim = map(int, values)
    correct = (p == int(b) * int(a[0]), q == int(b) * int(a[1]), scaled == 10 * p,
               product == scaled + q, remainder == product - int(c))
    result.update(zip(STEP_FLAGS, correct, strict=True))
    result["all_claimed_steps_valid"] = all(correct)
    result["final_matches_result"] = final_claim == remainder and final == remainder
    result["independently_verified"] = all(correct) and result["final_correct"] and result["final_matches_result"]
    return result


def candidate(row, text, tokens, grammar):
    tokens = list(tokens)
    if grammar.eos in tokens:
        tokens = tokens[:tokens.index(grammar.eos) + 1]
    verification = verify_trace(row, text)
    complete = grammar.complete(tokens)
    return {"completion": text, "token_ids": tokens, "new_tokens": len(tokens),
            "at_training_cap": len(tokens) >= 128, "grammar_complete": complete, "verification": verification,
            "eligible_for_student": complete and verification["independently_verified"] and len(tokens) <= 128}


def condition_counts(candidates):
    flags = ("grammar_valid", "bindings_valid", *STEP_FLAGS, "all_claimed_steps_valid", "final_correct",
             "final_matches_result", "independently_verified")
    return {"candidates": len(candidates), **{key: sum(c["verification"][key] for c in candidates) for key in flags},
            "grammar_complete": sum(c["grammar_complete"] for c in candidates),
            "eligible_at_128_tokens": sum(c["eligible_for_student"] for c in candidates)}


def collection_rows(root, config, scope="pilot"):
    if scope not in ("pilot", "full"):
        raise ValueError("Collection scope must be pilot or full")
    # The original helper verifies the exact immutable v3 manifest and all
    # 1440 fit IDs before performing its unchanged pilot selection.
    pilot = column.pilot_rows(root, config)
    if scope == "pilot":
        return pilot
    rows = [row for row in training_rows(root, config) if column.shape_of(row) == "hard_mixed"]
    if len(rows) != 240:
        raise ValueError("Full collection requires all 240 v3-fit hard-mixed questions")
    return sorted(rows, key=lambda row: hashlib.sha256(
        f"{column.SAMPLE_SEED}\n{row['expression']}".encode()).hexdigest())


def requested_conditions(condition="both"):
    if condition == "both":
        return CONDITIONS
    if condition not in CONDITIONS:
        raise ValueError("Requested condition must be both, unhinted or train_answer_hinted")
    return (condition,)


def mine(root, config, adapter, output, scope="pilot", condition="both"):
    import torch
    from transformers import set_seed
    from grpo_project.modeling import load_base
    from grpo_project.predict import load_adapter

    root = Path(root).resolve()
    adapter, output = (root / adapter).resolve(), (root / output).resolve()
    config = fresh.fresh_config(root, config)
    artifact = fresh.teacher_artifact(root, config, adapter)
    identity = artifact.get("identity", {})
    if (identity.get("config") != config or identity.get("config_hash") != config_hash(config)
            or identity.get("data", {}).get("train.csv") != CSV_HASHES["train.csv"]
            or "warm_start_sha256" in identity or not identity.get("frozen_base_sha256")):
        raise ValueError("Scaffolded teacher requires the complete fresh E106 training identity")
    if not output.is_relative_to(root) or output.suffix != ".jsonl":
        raise ValueError("Use a new Project 2 .jsonl output")
    raw_path, manifest_path, snapshots = output.with_suffix(".candidates.jsonl"), output.with_suffix(".manifest.json"), output.with_suffix(".sources")
    if any(path.exists() for path in (output, raw_path, manifest_path, snapshots)):
        raise FileExistsError("Scaffolded collection outputs already exist; never overwrite")
    rows = collection_rows(root, config, scope)
    selected_conditions = requested_conditions(condition)
    source_names = ["scripts/mine_scaffolded_arithmetic.py", "scripts/mine_fresh_columns.py",
                    "scripts/mine_column_scratchpad.py", "scripts/build_fresh_research_split.py",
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
    started, by_row = time.monotonic(), {row["id"]: [] for row in rows}
    report = {"model": MODEL, "revision": REVISION, "teacher": "fresh E106 SFT-only", "config": config,
              "config_hash": config_hash(config), "adapter": adapter.relative_to(root).as_posix(),
              "adapter_files": adapter_files, "teacher_identity_sha256": json_hash(identity),
              "data": {"train.csv": CSV_HASHES["train.csv"]}, "train_holdout": column.HOLDOUT,
              "sample_seed": column.SAMPLE_SEED, "ids": [row["id"] for row in rows], "sources": sources,
              "scope": scope, "requested_condition": condition, "requested_conditions": selected_conditions,
              "question_count": len(rows),
              "question_definition": "Exact v3-fit hard_mixed rows sorted by SHA256(seed842 + newline + unchanged expression); pilot takes first16, full takes all240; no answers or model scores select IDs",
              "group_size": 8, "temperature": 0.8, "max_new_tokens": 128, "batch_questions": 4,
              "scaffold_definition": DEFINITION, "result_max_digits": WIDTHS,
              "constraint_scope": "TRAIN-only copied LHS operands/prior own claims; no label or computed result enters grammar",
              "verifier_scope": "Separate TRAIN-only accept/reject of own claims; no corrected targets or new problem rows",
              "submission_inference": "Unchanged unconstrained native single greedy completion",
              "conditions": {name: {} for name in selected_conditions}}
    try:
        model, tokenizer, _ = load_base(config)
        model = load_adapter(model, config, adapter)
        model.eval()
        inventory = parameter_inventory(model, config["lora"], training=False)
        report.update(trainable_parameters=inventory["trainable_parameters"], adapter_parameters=inventory["adapter_parameters"])
        before = fresh.teacher_hashes(model)
        if before["base_sha256"] != identity["frozen_base_sha256"]:
            raise ValueError("Loaded original base differs from E106 training identity")
        grammars = {row["id"]: ArithmeticScaffold(tokenizer, row["expression"]) for row in rows}
        report["scaffolds"] = {key: grammar.identity() for key, grammar in grammars.items()}
        report["gpu"], report["torch"] = torch.cuda.get_device_name(0), str(torch.__version__)
        torch.cuda.reset_peak_memory_stats()
        for condition in selected_conditions:
            condition_index = CONDITIONS.index(condition)
            set_seed(config["seed"] + condition_index)
            all_candidates, eligible_questions = [], 0
            for start in range(0, len(rows), 4):
                batch = rows[start:start + 4]
                prompts = [tokenizer.apply_chat_template(prompt_for(row, condition), tokenize=False,
                           add_generation_prompt=True) for row in batch]
                inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
                prompt_length = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    generated = model.generate(**inputs, do_sample=True, temperature=0.8, top_p=1.0, top_k=None,
                        num_beams=1, num_return_sequences=8, max_new_tokens=128,
                        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, use_cache=True,
                        prefix_allowed_tokens_fn=scaffold_callback([grammars[row["id"]] for row in batch], prompt_length))
                tails = generated[:, prompt_length:].tolist()
                texts = tokenizer.batch_decode(tails, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                if len(tails) != 8 * len(batch) or len(texts) != len(tails):
                    raise ValueError("Unexpected generation group size")
                for index, row in enumerate(batch):
                    candidates = [candidate(row, text, tokens, grammars[row["id"]])
                                  for text, tokens in zip(texts[index * 8:(index + 1) * 8],
                                                         tails[index * 8:(index + 1) * 8], strict=True)]
                    eligible_questions += any(c["eligible_for_student"] for c in candidates)
                    all_candidates.extend(candidates)
                    record = {"id": row["id"], "expression": row["expression"], "answer": row["answer"],
                              "condition": condition, "prompt": prompts[index], "candidates": candidates}
                    append_jsonl(raw_path, record)
                    by_row[row["id"]].append(record)
                print(f"{condition}: {min(start + 4, len(rows))}/{len(rows)} original TRAIN questions", flush=True)
            report["conditions"][condition] = {**condition_counts(all_candidates), "questions": len(rows),
                "questions_with_eligible_trace": eligible_questions, "generation_seed": config["seed"] + condition_index}
        selected_questions = 0
        for row in rows:
            records = by_row[row["id"]]
            eligible = [(index, c) for index, record in enumerate(records)
                        for c in record["candidates"] if c["eligible_for_student"]]
            chosen = min(eligible, key=lambda item: (item[0], item[1]["new_tokens"])) if eligible else None
            selected_questions += chosen is not None
            append_jsonl(output, {"id": row["id"], "expression": row["expression"], "answer": row["answer"],
                "completions": [c["completion"] for record in records for c in record["candidates"]],
                "selected": chosen[1]["completion"] if chosen else None,
                "selected_condition": selected_conditions[chosen[0]] if chosen else None,
                "selected_independently_verified": chosen is not None})
        after = fresh.teacher_hashes(model)
        if (before != after or sources != {name: file_hash(root / name) for name in source_names}
                or adapter_files != {name: file_hash(adapter / name) for name in adapter_files}):
            raise ValueError("Frozen teacher/source changed during scaffolded collection")
        parameter_inventory(model, config["lora"], training=False)
        report["accepted_working_questions"] = selected_questions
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
    parser.add_argument("--condition", choices=("both", *CONDITIONS), default="both")
    args = parser.parse_args()
    print(json.dumps(mine(Path(__file__).resolve().parents[1], load(args.config), args.adapter, args.output,
                          scope=args.scope, condition=args.condition), indent=2))
