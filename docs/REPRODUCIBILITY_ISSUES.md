# Publication and reproducibility status — December 14, 2026

The Project 2 branch was publicly published and verified on December 14, 2026:
https://github.com/carson-sun-dev/dl_project1_resnet/tree/project2-grpo

The branch and rendered README are accessible without authentication. This is the
correct Project 2 URL for the report's first page. This documentation cleanup does
not modify the report PDF. The branch derives only from the approved reviewed ZIP;
no private research tree or excluded course assets are included. Project 1's
`main` branch is unchanged.

The revised eight-page report is complete at
`reports/Project2_Final_Report_Revised.pdf` in the private development workspace.
`REPORT_OUTLINE.md` is supporting documentation. The PDF retains official validation
excerpts and is withheld from this public payload pending clearance. Each team
member must upload a copy to Brightspace.

Fresh Full1800 SFT was evaluated exactly once for reporting on December7:
292/300(97.33%), easy100/100, medium100/100, hard92/100, zero invalid. Saved
seed847/prompt/parser/greedy128/batch16 were used on the local RTX5070 Laptop GPU;
117.313s. No model selection followed. FinalGRPO retains its existing295/300,
easy100, medium100, hard95. CONT was not separately evaluated: its adapter bytes
equal finalGRPO. This supports CONT-equivalent weights under the final policy,
not a new measured CONT score. Hardware and stage seeds differ; the three-answer
difference after continuation is descriptive. GRPO itself has no demonstrated gain:
zero group reward variance, beta0, zero logged losses/gradient norms and unchanged
adapter. Historical E185/E186 both294/300 remain a separate lineage.

The1200-row question/answer/trace corpus, original starter files, duplicate parser
copies, replay IDs, and validation-example document are withheld. See
[the audit](DATA_REDISTRIBUTION_AUDIT.md) for evidence and exact private restoration.
Authorized access to the original archives and saved corpus/replay is required for
training reproduction. Inference requires independently restored original parser
bytes. Public availability of this branch does not grant redistribution rights
for withheld course assets or replace applicable course/Kaggle and upstream terms.
Attribution is retained. Resolve those terms before sharing withheld assets;
no permission is inferred from silence.

The final adapter and unchanged CSV remain directly included. The original
reviewed-file hashes are in `RELEASE_MANIFEST.json`, anchored to commit
`8c1b1206d8ba98c18b2a19478e355dcc2a1e1940`. Because this cleanup changes only
the four named Markdown files and leaves the manifest frozen, its full-file check
on the documentation-updated branch will report those document hash mismatches.
Use a separate worktree at the original commit for the integrity and reproduction
commands, as described in the README. All other file hashes remain unchanged.

The earlier authorized Fresh SFT validation is the only added model execution
reported in the release evidence. This documentation cleanup performs no model
execution, TEST inference, retraining, new experiments or paid-resource work.
No clean-room training or TA inference rerun is claimed.

The ledger preserves166 saved aggregate snapshots; narrative-only attempts remain
in private history without fabricated metrics. Public1.00000(180/180) is user-reported;
private/final score unknown. Competition: Dec13,2026 11:59pmET; report: Dec15,2026
11:59pmET. Public publication is complete; access to withheld assets and the
reproduction limitations above remain separate requirements.
