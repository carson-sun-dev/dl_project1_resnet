"""One fresh full-v3 acquisition using the byte-frozen D24 program/prompt."""

import argparse
import json
import time
from pathlib import Path

from grpo_project.compliance import parameter_inventory
from grpo_project.config import MODEL, REVISION, config_hash, load
from grpo_project.data import CSV_HASHES
from grpo_project.tracking import append_jsonl
from grpo_project.utils import file_hash, json_hash, read_json, run_lock

if __package__:
    from . import mine_complement100_pilot as pilot
else:
    import mine_complement100_pilot as pilot

PROTOCOL = "experiments/complement100_recipe.json"
PROTOCOL_SHA256 = "cfebf062403d7568642b740ea571b59217e37f5f1d6357ecd880008a050c307e"
PILOT_SOURCE_SHA256 = "20f8b509d762fc104af99f7b0092104e103e74716ce3c27c62fddcb4e05015ff"
FORMS, old, earlier = pilot.FORMS, pilot.old, pilot.earlier
reference_config, teacher_config = pilot.reference_config, pilot.teacher_config
teacher_artifact, Complement100Scaffold = pilot.teacher_artifact, pilot.Complement100Scaffold
prompt_for, candidate, condition_counts = pilot.prompt_for, pilot.candidate, pilot.condition_counts
_LOADED = {**pilot._LOADED, Path(pilot.__file__).name: file_hash(pilot.__file__)}


def protocol(root):
    if (
        file_hash(Path(root) / PROTOCOL) != PROTOCOL_SHA256
        or file_hash(Path(root) / "scripts/mine_complement100_pilot.py") != PILOT_SOURCE_SHA256
    ):
        raise ValueError("Full complement100 recipe or frozen D24 source differs")
    pilot.protocol(root)
    return read_json(Path(root) / PROTOCOL)


def collection_rows(root, config):
    groups = pilot.populations(root, config)
    rows = [row for form in FORMS for row in groups[form]]
    if len(rows) != 480 or len({row["id"] for row in rows}) != 480:
        raise ValueError("Full D25 acquisition requires480 distinct original v3FIT rows")
    return groups, rows


def pilot_gate(root, prereg):
    path = Path(root) / prereg["pilot"]["path"]
    manifest = read_json(path.with_suffix(".manifest.json"))
    accepted = manifest.get("accepted_questions_by_form", {})
    if (
        manifest.get("status") != "complete"
        or manifest.get("scope") != "pilot"
        or manifest.get("preregistration_sha256") != pilot.PROTOCOL_SHA256
        or manifest.get("sources", {}).get("scripts/mine_complement100_pilot.py") != PILOT_SOURCE_SHA256
        or set(accepted) != set(FORMS)
        or any(accepted[form] < 12 for form in FORMS)
        or manifest.get("passes_predeclared_per_form_gates") != dict.fromkeys(FORMS, True)
        or manifest.get("passes_predeclared_full_collection_gate") is not True
        or manifest.get("all_base_and_lora_tensors_unchanged") is not True
        or not manifest.get("frozen_teacher_before")
        or manifest.get("frozen_teacher_before") != manifest.get("frozen_teacher_after")
        or file_hash(path) != manifest.get("traces_sha256")
        or file_hash(path.with_suffix(".candidates.jsonl")) != manifest.get("candidates_sha256")
    ):
        raise ValueError("D24 per-form acquisition gates or immutable pilot provenance failed")
    return manifest, file_hash(path.with_suffix(".manifest.json"))


def mine(root, config, adapter, output, preflight_only=False):
    root = Path(root).resolve()
    prereg = protocol(root)
    config = teacher_config(root, config)
    groups, rows = collection_rows(root, config)
    _, grammars, preflight = pilot.cpu_preflight(root, groups)
    if preflight_only:
        return {
            "status": "cpu_preflight_only",
            "questions": 480,
            "questions_by_form": dict.fromkeys(FORMS, 240),
            "cpu_preflight": preflight,
            "generation_seed": 841,
            "sample_seed": 842,
            "preregistration_sha256": PROTOCOL_SHA256,
        }
    adapter, output = (root / adapter).resolve(), (root / output).resolve()
    if (
        not output.is_relative_to(root)
        or output.relative_to(root).as_posix() != prereg["collection"]["output"]
    ):
        raise ValueError("Use the locked fresh D25 output path")
    gate, gate_sha = pilot_gate(root, prereg)
    with run_lock(output.with_suffix(".run.lock")):
        return _mine_locked(root, config, adapter, output, rows, grammars, preflight, gate, gate_sha)


def _mine_locked(root, config, adapter, output, rows, preflight_grammars, preflight, gate, gate_sha):
    import torch
    from transformers import set_seed
    from grpo_project.modeling import load_base
    from grpo_project.predict import load_adapter

    artifact = teacher_artifact(root, config, adapter)
    if (
        gate["teacher_identity_sha256"] != json_hash(artifact["identity"])
        or gate["adapter_sha256"] != artifact["adapter_sha256"]
    ):
        raise ValueError("Full acquisition teacher differs from passed D24")
    raw_path, manifest_path, snapshots = (
        output.with_suffix(".candidates.jsonl"),
        output.with_suffix(".manifest.json"),
        output.with_suffix(".sources"),
    )
    if any(path.exists() for path in (output, raw_path, manifest_path, snapshots)):
        raise FileExistsError("D25 already exists; full acquisition runs only once")
    source_names = [
        "scripts/mine_complement100_full.py",
        "scripts/mine_complement100_pilot.py",
        "scripts/mine_block100_pilot.py",
        "scripts/mine_unsigned_tail_pilot.py",
        "scripts/mine_four_fact_horner.py",
        "scripts/mine_subtract_first.py",
        "scripts/assay_conditional_signal.py",
        "scripts/mine_scaffolded_arithmetic.py",
        "scripts/mine_fresh_columns.py",
        "scripts/mine_column_scratchpad.py",
        "scripts/build_fresh_research_split.py",
        "scripts/collect_v4_confirmation.py",
        "scripts/confirmation_inputs.py",
        reference_config(root).relative_to(root).as_posix(),
        config["train_holdout"]["path"],
        PROTOCOL,
        pilot.PROTOCOL,
        pilot.pilot.PROTOCOL,
        old.PROTOCOL,
        *("src/grpo_project/" + path.name for path in (root / "src/grpo_project").glob("*.py")),
    ]
    sources = {name: file_hash(root / name) for name in source_names}
    if any(sources["scripts/" + name] != sha for name, sha in _LOADED.items()):
        raise ValueError("Loaded frozen helper source differs")
    adapter_files = {
        name: file_hash(adapter / name)
        for name in ("artifact.json", "adapter_model.safetensors", "adapter_config.json")
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    for path in (output, raw_path):
        with path.open("x", encoding="utf-8"):
            pass
    for name in source_names:
        target = snapshots / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    (snapshots / "teacher_artifact.json").write_bytes((adapter / "artifact.json").read_bytes())
    gate_path = root / "artifacts/D24_COMPLEMENT100_PILOT.manifest.json"
    (snapshots / "D24_gate.manifest.json").write_bytes(gate_path.read_bytes())
    report = {
        "model": MODEL,
        "revision": REVISION,
        "teacher": "frozen fresh E155 SFT",
        "config": config,
        "config_hash": config_hash(config),
        "adapter": adapter.relative_to(root).as_posix(),
        "adapter_sha256": artifact["adapter_sha256"],
        "adapter_files": adapter_files,
        "teacher_identity_sha256": json_hash(artifact["identity"]),
        "sources": sources,
        "data": {"train.csv": CSV_HASHES["train.csv"]},
        "train_holdout": config["train_holdout"],
        "scope": "full",
        "frozen_D24_source_sha256": PILOT_SOURCE_SHA256,
        "pilot_gate_manifest_sha256": gate_sha,
        "pilot_raw_samples_reused": False,
        "ids": [row["id"] for row in rows],
        "forms": FORMS,
        "sample_seed": 842,
        "generation_seed": 841,
        "preregistration_sha256": PROTOCOL_SHA256,
        "cpu_preflight": preflight,
        "condition": "unhinted",
        "group_size": 8,
        "temperature": 0.8,
        "batch_questions": 4,
        "max_new_tokens": 128,
        "teacher_native_inference_prompt": config["inference"]["prompt"],
        "collection_prompt_id": "complement100_unified_collection_v1",
        "collection_prompt_override": True,
        "fixed_collection_prompt_across_forms": True,
        "constraint_scope": "Only original/prior own digit strings copied; EVERY RHS and FINAL freely sampled; LOW and L chunks are lexical copied TRAIN LHS context, not extra computedclaims.",
        "verifier_scope": "TRAIN-only Boolean checks; no corrected targets/new questions or heldout data/reward.",
        "pilot_minimum_fully_verified_questions_each_form": 12,
        "questions_each_form": 240,
        "subtraction_caution": "Future inference must generate allcopies andresults; constrained acquisition doesnot establishstudentaccuracy.",
        "inference": "No native package/candidate changes; future inference remains one fixed-prompt greedy<=128completion.",
    }
    model, before, after, status = None, None, None, "failed"
    started = time.monotonic()
    try:
        model, tokenizer, _ = load_base(config)
        model = load_adapter(model, config, adapter)
        model.eval()
        inventory = parameter_inventory(model, config["lora"], training=False)
        if inventory["adapter_parameters"] != 955392:
            raise ValueError("Loaded frozen E155 LoRA count differs")
        report.update(
            trainable_parameters=inventory["trainable_parameters"],
            adapter_parameters=inventory["adapter_parameters"],
        )
        before = earlier.fresh.teacher_hashes(model)
        if before["base_sha256"] != artifact["identity"]["frozen_base_sha256"]:
            raise ValueError("Loaded original base differs from E155 identity")
        grammars = {row["id"]: Complement100Scaffold(tokenizer, row["expression"]) for row in rows}
        if any(grammar.identity() != preflight_grammars[key].identity() for key, grammar in grammars.items()):
            raise ValueError("Loaded tokenizer differs from cached preflight")
        report["scaffolds"] = {key: grammar.identity() for key, grammar in grammars.items()}
        report["gpu"], report["torch"] = torch.cuda.get_device_name(0), str(torch.__version__)
        torch.cuda.reset_peak_memory_stats()
        set_seed(841)
        all_candidates = {form: [] for form in FORMS}
        accepted = dict.fromkeys(FORMS, 0)
        for start in range(0, len(rows), 4):
            batch = rows[start : start + 4]
            messages = [prompt_for(row) for row in batch]
            prompts = [
                tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
                for message in messages
            ]
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(
                model.device
            )
            length = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=0.8,
                    top_p=1.0,
                    top_k=None,
                    num_beams=1,
                    num_return_sequences=8,
                    max_new_tokens=128,
                    use_cache=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                    prefix_allowed_tokens_fn=earlier.arithmetic.scaffold_callback(
                        [grammars[row["id"]] for row in batch], length, group_size=8
                    ),
                )
            tails = generated[:, length:].tolist()
            texts = tokenizer.batch_decode(
                tails, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            if len(tails) != 8 * len(batch) or len(texts) != len(tails):
                raise ValueError("Unexpected native G8 output grouping")
            for index, row in enumerate(batch):
                form = old.operands(row["expression"])[0]
                part = slice(index * 8, (index + 1) * 8)
                candidates = [
                    candidate(row, text, tokens, grammars[row["id"]])
                    for text, tokens in zip(texts[part], tails[part], strict=True)
                ]
                eligible = [item for item in candidates if item["eligible_for_student"]]
                selected = min(eligible, key=lambda item: item["new_tokens"]) if eligible else None
                accepted[form] += selected is not None
                all_candidates[form].extend(candidates)
                append_jsonl(
                    raw_path,
                    {
                        "id": row["id"],
                        "expression": row["expression"],
                        "answer": row["answer"],
                        "form": form,
                        "condition": "unhinted",
                        "prompt_messages": messages[index],
                        "prompt": prompts[index],
                        "candidates": candidates,
                    },
                )
                append_jsonl(
                    output,
                    {
                        "id": row["id"],
                        "expression": row["expression"],
                        "answer": row["answer"],
                        "completions": [item["completion"] for item in candidates],
                        "selected": selected["completion"] if selected else None,
                        "selected_condition": "unhinted" if selected else None,
                        "selected_independently_verified": selected is not None,
                    },
                )
            print(f"unhinted: {min(start + 4, len(rows))}/{len(rows)} original FIT questions", flush=True)
        after = earlier.fresh.teacher_hashes(model)
        if (
            before != after
            or sources != {name: file_hash(root / name) for name in source_names}
            or adapter_files != {name: file_hash(adapter / name) for name in adapter_files}
            or file_hash(gate_path) != gate_sha
        ):
            raise ValueError("Frozen E155/source changed during D25 acquisition")
        parameter_inventory(model, config["lora"], training=False)
        report.update(
            accepted_working_questions=sum(accepted.values()),
            accepted_questions_by_form=accepted,
            conditions={
                form: {
                    **condition_counts(all_candidates[form], form),
                    "questions": 240,
                    "questions_with_eligible_trace": accepted[form],
                }
                for form in FORMS
            },
        )
        status = "complete"
    except BaseException as exc:
        report["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        if model is not None:
            torch.cuda.synchronize()
            if after is None:
                try:
                    after = earlier.fresh.teacher_hashes(model)
                except Exception as exc:
                    report["tensor_verification_error"] = type(exc).__name__ + ": " + str(exc)
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        report.update(
            status=status,
            seconds=time.monotonic() - started,
            frozen_teacher_before=before,
            frozen_teacher_after=after,
            all_base_and_lora_tensors_unchanged=before is not None and before == after,
            traces_sha256=file_hash(output),
            candidates_sha256=file_hash(raw_path),
        )
        with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            mine(
                Path(__file__).resolve().parents[1],
                load(args.config),
                args.adapter,
                args.output,
                args.preflight_only,
            ),
            indent=2,
        )
    )
