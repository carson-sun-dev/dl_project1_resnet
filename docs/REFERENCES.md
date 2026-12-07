# Sources and implementation provenance

- Course-provided `project2.pdf` (four pages), `project2_data.zip`, and
  `project2_starterkit.zip`, inspected December 3, 2026. Input and starter hashes
  are in `official/manifest.json`; competition rules are in `AGENTS.md`.
- Official starter `baseline.py`, `reward.py`, README, notebook and requirements.
  Private `official/starter/` references preserve original bytes. Both public
  reward/parser copies are withheld and must be restored byte-for-byte from an
  authorized starter archive; baseline-compatible model loading, LoRA construction and GRPO arguments
  are adapted into the project package. No external training data is introduced.
- Qwen team, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
  revision `7ae557604adf67be50417f59c2c2f167def9a775`. Only metadata was downloaded
  during infrastructure implementation.
- Hu et al., [LoRA](https://arxiv.org/abs/2106.09685).
- Hayou, Ghosh and Yu, [LoRA+](https://arxiv.org/abs/2402.12354): motivation
  for E87's unequal A/B learning rates. We use PEFT 0.15.2's native optimizer
  grouping with PyTorch AdamW and the unchanged native Trainer scheduler.
- Shao et al., [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300).
- Zelikman et al., [STaR](https://arxiv.org/abs/2203.14465): inspiration for
  training on the specified model's own successful reasoning. Our mining uses
  only original train questions, compares final outputs with provided labels,
  and does not use an external teacher or solver. Earlier mining was unconditioned;
  the new STaR-style rationalization pilot supplies ONLY an original TRAIN answer
  to the OWN model, then strips the hint from student SFT inputs. This is not an
  inference procedure. Generated intermediate steps are not independently verified.
- Hugging Face [TRL 0.18.1](https://github.com/huggingface/trl/tree/v0.18.1),
  [Transformers 4.52.4](https://github.com/huggingface/transformers/tree/v4.52.4),
  [PEFT 0.15.2](https://github.com/huggingface/peft/tree/v0.15.2),
  [Accelerate 1.7.0](https://github.com/huggingface/accelerate/tree/v1.7.0), and
  [Datasets 3.6.0](https://github.com/huggingface/datasets/tree/3.6.0).
  Installed pinned source was inspected for generation buffering, sampling,
  skipped-batch loaders, and checkpoint/RNG/scaler APIs.
- Previous team repository `../dl_project1_resnet`, read-only at HEAD
  `d1e3bb93b02686bc87ce639ac882f7e44a3e81e2`. The cross-platform `run_lock`, atomic
  JSON/checkpoint replacement, RNG capture/restoration, precision/identity checks,
  verified backups and uninterrupted-vs-resumed test approach were adapted from
  `src/utils.py`, `src/train.py`, `final_model/src/final_refit.py`, and their tests.
  Project 2 has no runtime dependency on that repository, and it was not modified.
- OpenAI Codex (coding LLM assistance), December 2026: material inspection,
  architecture/planning, code generation, test construction, debugging and
  documentation. No external LLM is used as a training teacher, reward model,
  arithmetic solver or inference service.
- [Matplotlib 3.10.0](https://matplotlib.org/3.10.0/): rendering saved training
  diagnostics only; no new training data or model predictions.
- Liu et al., [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783):
  motivation for E48's native TRL constant-length GRPO normalization. Group
  mean/std advantages remain unchanged; this tests the length-normalization
  component rather than claiming reproduction of the full paper recipe.

Retain this attribution and relevant external-code notices in the final report
and public repository. Library licenses remain with their respective projects.
