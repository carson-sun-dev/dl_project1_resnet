# Release redistribution audit — status updated December 14, 2026

The reviewed Project 2 branch was publicly published and verified on December 14,
2026 at https://github.com/carson-sun-dev/dl_project1_resnet/tree/project2-grpo.
The branch and rendered README are accessible without authentication. Publication
does not extend permission to share the withheld course assets below. No excluded
assets or private report are included in the public branch.

## Evidence and limits

The supplied `project2.pdf` pages 1–4 require a public code repository, adapter,
submission CSV, and inference script. They specify permitted model/data use but
do not state a redistribution license for the dataset or starter. The supplied
starter archive contains README, baseline, notebook, requirements, reward/parser,
and four CSVs; it contains no license file. Neither this requirement for public
code nor model-generated reasoning establishes permission to publish course data.
The private implementation plan already identified competition redistribution
terms as an unresolved input. Registered Kaggle rules and course announcements
were not supplied for this review; their restrictions remain unverified.

This audit records what the local materials establish. It does not assert that
redistribution is prohibited or permitted. Obtain the applicable course/Kaggle
terms or written permission from the material owner before sharing withheld assets.

## Changes to the publication payload

| Material | Finding | Disposition |
| --- | --- | --- |
| `artifacts/C100_FULL1800_20261205/targets.jsonl` | 1,200 original TRAIN expressions and provided answers, selected traces, and sampled completions. Derived supervision still reproduces competition data. | Withheld in full; exact SHA256 remains in configs/external-asset manifest. |
| Original `official/starter/` files | Five supplied source/documentation files were included byte-for-byte. No redistribution grant was found locally. | All five withheld; original private references preserved. |
| Two `grpo_project/reward.py` copies | Exact copies of the supplied reward/parser, including inside frozen inference-source layout. | Withheld from the public payload; restore exact bytes privately before execution. No replacement parser was written. |
| 600-ID replay manifest | Dataset-specific subset membership, rather than questions/answers. | Conservatively withheld; exact hash retained. |
| `docs/VALIDATION_EXAMPLES.md` | Original validation expressions/labels plus model completions. | Withheld; aggregate results retained. |
| Official CSVs/archives, TEST question/completion traces, caches, credentials | Already excluded from the prior public payload. | Remain excluded. |
| Adapter, `submission.csv`, aggregate metrics/rewards, code/configs and attribution | Required result artifacts and reproducibility metadata; no raw question corpus. Source includes attributed adaptations of starter interfaces. | Published in the reviewed Project 2 branch. Withheld course assets remain excluded; public hosting does not extend their redistribution permissions. |

The original ZIP and all removed bytes are preserved outside this repository in
the private development archive. No frozen V11 release, adapter, prediction CSV,
historical score, or official input was changed. The revised ZIP is built from an
explicit manifest; it excludes `.git`, ignored/private dependencies, and unreviewed
files. Do not publish the original unsanitized ZIP.

## Reproduction without redistributing assets

For the full-file manifest check, use the original reviewed commit in a separate
worktree as described in README.md. The manifest remains frozen; the four
publication-document hashes differ on the updated branch. Code, model and
experimental files remain unchanged.

Independently obtain the authorized course archives. Restore the two unchanged
parser copies using:

```bash
python scripts/prepare_course_assets.py --starter-zip /private/project2_starterkit.zip
python scripts/verify_release.py --require-inference
```

For exact training reproduction, also obtain authorized access to the **saved**
corpus and replay manifest, then pass `--targets /private/targets.jsonl` and
`--replay /private/C100_FULL1800_20261205_replay.json` to that preparation command.
`python scripts/verify_release.py --require-training` checks their original hashes.
Original course archives at the repository root are also required by
`python -m grpo_project prepare`. Restored assets and extracted course references
are ignored by Git and excluded from the publication manifest. Corpus regeneration
is not offered as an equivalent substitute; the full teacher/collection lineage
is not self-contained in this release.

## Remaining asset-access and redistribution requirements

1. Resolve course/Kaggle redistribution terms and upstream permission for
   course-derived code. Keep withheld assets private unless permission covers them.
2. Provide graders an authorized path to the exact private training dependencies;
   public training reproduction is incomplete without them. Public inference also
   requires separately obtained original parser bytes.
3. Public publication and unauthenticated branch/README access were verified on
   December 14, 2026 at the branch URL above. This documents code availability;
   it does not grant permission to redistribute withheld datasets or dependencies.
4. The revised report is eight pages and exists locally. Its representative
   validation excerpts are retained for grading; the PDF is **not** included in
   this publication payload. Clear those excerpts before attaching it publicly.
