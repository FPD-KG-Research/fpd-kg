# MetaQA workflow

Expected files: `data/metaqa/kb.txt` uses `head|relation|tail`; each `1-hop`, `2-hop`, `3-hop` directory contains `qa_train.txt`, `qa_dev.txt`, `qa_test.txt`, each line `question with [topic]` TAB `answer1|answer2`.

The same budget parameters must be used for mining/export, target construction and inference. `--train-limit-per-hop 0` / `--dev-limit-per-hop 0` / `--limit-per-hop 0` means all questions. Default limits are functional examples; choose and record the budgets for each experiment.

## 1. Export answer-reaching training trajectories

```powershell
python -m experiment_tools.fpdkg_v2.metaqa_dataset_builder --root-1hop data/metaqa/1-hop --root-2hop data/metaqa/2-hop --root-3hop data/metaqa/3-hop --kb data/metaqa/kb.txt --output-dir runs/metaqa-export --posterior-variant uniform_successful_trajectories --export-trajectories --train-limit-per-hop 0 --dev-limit-per-hop 0
```

This first pass exports evidence for offline scoring. Do not train Full FPD-KG from the uniform export targets.

## 2. Explicitly score and expand the validated cache

Set `FPDKG_MODEL_CONFIG` and its configured API-key environment variable as described in [API configuration](USAGE.md#api-configuration). The following command incurs API usage:

```powershell
python -m experiment_tools.darekg_fpd.fpd_llm_path_scorer --trajectory-jsonl runs/metaqa-export/train_successful_trajectories_for_scoring.jsonl --output-jsonl runs/metaqa-scores.jsonl --cost-tsv runs/metaqa-score-cost.tsv --model-name gpt-4o --failure-policy skip --augmented-trajectory-jsonl runs/metaqa-scored-trajectories.jsonl
```

The augmented file propagates a validated scoring-unit score to its realizations. Failed/unscored units have no LLM-derived targets. `error` is an alternative failure policy. Supply caches with the matching scoring protocol and provenance; heuristic values are not LLM scores.

## 3. Construct targets with the same pool

```powershell
python -m experiment_tools.fpdkg_v2.metaqa_dataset_builder --root-1hop data/metaqa/1-hop --root-2hop data/metaqa/2-hop --root-3hop data/metaqa/3-hop --kb data/metaqa/kb.txt --output-dir runs/metaqa-data --posterior-variant llm_soft_posterior --train-llm-score-jsonl runs/metaqa-scored-trajectories.jsonl --train-limit-per-hop 0 --dev-limit-per-hop 0
```

The fixed inference pool is generated without gold answers or teacher scores. Training labels and trajectory mass are attached only afterwards. Frontier decisions outside independent deployment supports are omitted and remaining mass is normalized. The terminal target attributes each successful trajectory over its complete outputs, not just gold outputs. Development answer labels are used for metrics/model selection, never model features.

## 4. Train and infer

```powershell
python -m experiment_tools.fpdkg_v2.train_student --dataset-dir runs/metaqa-data --model-name models/bert-base-uncased --output-dir runs/metaqa-student --max-steps 50
python -m experiment_tools.fpdkg_v2.metaqa_rollout_eval --root-1hop data/metaqa/1-hop --root-2hop data/metaqa/2-hop --root-3hop data/metaqa/3-hop --kb data/metaqa/kb.txt --checkpoint runs/metaqa-student/student_state_dict.pt --model-name models/bert-base-uncased --output-dir runs/metaqa-test --split test --limit-per-hop 0 --frontier-policy fixed
```

`50` is an example step count. Set the training schedule, temperatures and lambda weights on development data. The default adapter uses the frontier head as auxiliary supervision and the candidate head for final scoring, which is explicitly allowed on manuscript page 5. Changing to student-dependent rollout changes the pool and requires the explicit experimental flag; it is not the default paper-aligned workflow.

## Ablations

| Variant | Target construction | lambda-f / lambda-p / lambda-a |
|---|---|---|
| Answer-only | any target file; teacher objectives disabled | 0 / 0 / 1 |
| Answer + Terminal Posterior | LLM soft | 0 / 1 / 1 |
| Hard Top-1 Trajectory | hard_top1_llm | 1 / 0 / 1 |
| Uniform Trajectory Posterior | uniform_successful_trajectories | 1 / 0 / 1 |
| Heuristic Trajectory Posterior | heuristic_posterior | 1 / 0 / 1 |
| LLM Soft Frontier Posterior | llm_soft_posterior | 1 / 0 / 1 |
| Full FPD-KG | llm_soft_posterior | 1 / 1 / 1 |

These unit weights illustrate which objectives are enabled. Choose their values on development data; keep pools and search budgets fixed across ablations.
