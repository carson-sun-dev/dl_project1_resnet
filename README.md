# Project 2: Complement100 full-TRAIN LoRA + GRPO

Team: Xiangchen Han; Kaishuai Sun; Shaohan Yang.

**Publicly published and verified on December 14, 2026.** Project 2 branch:
https://github.com/carson-sun-dev/dl_project1_resnet/tree/project2-grpo

This branch has independent Project 2 history and its own release files at the
repository root. Project 1 remains on `main`. The branch and rendered README are
publicly accessible without authentication. Read the
[redistribution audit](docs/DATA_REDISTRIBUTION_AUDIT.md) for the exclusions and
private dependencies that still apply.

This repository was prepared solely from `Project2_GRPO_reviewed_20261207.zip`
(SHA256 `72a2295e94f2ca1dbcc1130added4edb5ffeb2ace1c53a8451dd3c7891ab3565`).
The published release retains the reviewed model, inference source/config and
submission bytes. This December 14 cleanup changes only the four publication
documents; it does not change code, model files, predictions or experimental
evidence. Restricted course assets and private dependencies remain excluded.

Frozen **V11_C100_FULL1800** retains official validation **295/300 (98.33%)**:
easy100/100, medium100/100, hard95/100, zero invalid. User-reported Kaggle public
**1.00000 (180/180)**; private/final score unknown. No perfect private or fresh-question
generalization is claimed.

Only Qwen/Qwen2.5-0.5B-Instruct at revision
`7ae557604adf67be50417f59c2c2f167def9a775` is used. Base weights remain frozen.
LoRA: q/v rank8 alpha16; gate/up/down rank1 alpha2, all24layers;
**955392 actual training parameters**. Retained model/config/inference bytes come
from the frozen final run. No training, TEST inference, paid resources, or research
was performed in this revision.

## Saved SFT / continuation / GRPO comparison

| Stage | Overall /300 | Easy /100 | Medium /100 | Hard /100 | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| Full1800 Fresh SFT | 292 (97.33%) | 100 | 100 | 92 | One reporting-only pass, Dec7 |
| Full1800 CONT | Not separately evaluated | — | — | — | Adapter bytes equal final GRPO |
| Final GRPO / V11 | 295 (98.33%) | 100 | 100 | 95 | Existing frozen evaluation |

Fresh SFT used its saved complement100_v1/official-parser/seed847/greedy128/batch16
configuration on the local RTX5070 Laptop GPU, 117.313s, zero invalid. Its aggregate
receipt is in `evidence/full1800_fresh_SFT_validation.json`; raw traces are private.
This was for reporting only and did not select or change a model. The three-answer
difference follows continuation; hardware and stage seeds differ, so this is not
an isolated causal estimate. CONT was not rerun. CONT and finalGRPO adapter SHA256
are identical; all saved GRPO groups have zero reward variance, beta0 and zero
logged loss/gradients. GRPO ran150updates, with **no demonstrated RL accuracy gain**.
Historical E185/E186 both294/300 remain a separate lineage.

## Verify the original reviewed snapshot

`RELEASE_MANIFEST.json` records the original reviewed snapshot at commit
`8c1b1206d8ba98c18b2a19478e355dcc2a1e1940`, including its Markdown hashes.
The manifest remains unchanged in this documentation-only cleanup. Its full-file
check on the updated branch will therefore flag the four edited documents.
For the integrity check and reproduction commands below, use that original
snapshot in a separate worktree:

```bash
git worktree add --detach ../project2-grpo-reviewed 8c1b1206d8ba98c18b2a19478e355dcc2a1e1940
cd ../project2-grpo-reviewed
```

All non-documentation files retain their original Git blob hashes. The original
snapshot contains historical publication wording; use this branch's current
documentation for the public URL and publication status.

## Reproduce final inference

The publication payload withholds original starter files, both unchanged parser
copies, derived TRAIN targets/replay IDs, and validation examples until applicable
permissions are established. Obtain the original course starter independently.
Restore exact parser bytes locally before importing model code:

```bash
python scripts/prepare_course_assets.py --starter-zip /private/project2_starterkit.zip
python scripts/verify_release.py --require-inference
```

In an isolated environment, the remote training environment used Python3.12.3:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-resolved.txt
python -m pip install -e .
python final_model/run_inference.py --input YOUR_QUESTIONS.csv --output NEW_OUTPUT_DIRECTORY
```

The last command is for a future authorized reproduction. Input: id,expression
(optional difficulty is ignored). Final policy: complement100_v1, unchanged official
parser, batch16, seed1063, do_sample=False, num_beams=1, num_return_sequences=1,
max_new_tokens128. One completion per row; no calculator, retrieval, routing, repair,
voting, or ensemble. `submission.csv` is the unchanged existing600-row export.
The exact original export script/invocation are in `provenance/`; the portable
entry uses the same frozen policy. No new TEST inference was run.

## Reproduce training

Exact training reproduction is **not self-contained in the public payload**.
Independently obtain authorized course archives `project2.pdf`, `project2_data.zip`,
`project2_starterkit.zip` and place them at the root; original hashes are in
`official/manifest.json`. Obtain authorized access to the saved corpus/replay,
then restore them without changing their original config hashes:

```bash
python scripts/prepare_course_assets.py --starter-zip project2_starterkit.zip \
  --targets /private/targets.jsonl --replay /private/C100_FULL1800_20261205_replay.json
python scripts/verify_release.py --require-training
bash reproduce_train.sh
```

These are future execution instructions, not new jobs. Restored course assets are
Git-ignored and excluded from publication archives. No alternative regenerated
corpus is claimed equivalent. Full teacher/collection reconstruction needs the
private lineage. Training uses only official1800TRAIN: freshSFT675steps/3epochs/
LR2e-4/seed847 -> FULL paired-view CONT1350steps/3epochs/LR5e-5/seed1062 ->
official-reward GRPO150steps/LR1e-5/G16/T0.7/beta0/seed1063. Health checkpoint5
verification/resume and actual955392-parameter checks are retained. Old TRAIN-v3/v4
diagnostics are retired for the full-data lineage.

## Report, evidence and limitations

The revised **eight-page report is complete locally** at
`reports/Project2_Final_Report_Revised.pdf` in the private workspace; it is withheld
from this payload because it retains representative official validation excerpts.
The outline is supporting material. Clear excerpts before attaching the PDF publicly.
Each team member must upload a report copy to Brightspace.

`evidence/` preserves saved aggregates,166 experiment snapshots and training rewards;
`notebooks/evidence.ipynb` executes saved-file display only. No clean-room training
or TA inference rerun is claimed. Final training times129.351/250.690/492.788s on
RTX4090; peaks6.265/6.265/6.850GiB. Existing final validation42.301s; existing local
TEST export167.836s. Validation was repeatedly consulted and is not pristine.
See [remaining blockers](docs/REPRODUCIBILITY_ISSUES.md) and
[attribution](docs/REFERENCES.md). No repository-wide license is asserted over
course or third-party code. Public hosting does not grant permission to
redistribute withheld course assets or override applicable upstream terms;
attribution alone does not settle those rights.
