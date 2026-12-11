# Installation and usage

## Install and check

Use Python 3.10 in a new environment with the tested dependency constraints.
Run these commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]" -c requirements-tested-cpu.txt
python -m pytest -q
python tools/verify_artifact.py
```

On Linux/macOS, activate with `source .venv/bin/activate`. For CUDA, install a
compatible PyTorch build instead of the CPU package. Tests use synthetic graphs,
tiny random BERT models and mocked API responses; they make no paid API calls and
do not measure benchmark accuracy.

Download BERT once before training or inference; this command requires network
access:

```powershell
python -c "from transformers import AutoModel,AutoTokenizer; n='bert-base-uncased'; p='models/bert-base-uncased'; AutoTokenizer.from_pretrained(n).save_pretrained(p); AutoModel.from_pretrained(n).save_pretrained(p)"
```

Training and inference default to local model loading. Model weights and
benchmark datasets are excluded from the repository.

## Workflows

- [MetaQA](METAQA.md): export trajectories, obtain offline scores, construct
  targets, and train/evaluate with a fixed question/KG/budget-only candidate pool.
- [Freebase reference adapter](FREEBASE_REFERENCE.md): build frozen program
  pools from local triples and question-side linking, score training programs,
  and train/evaluate the shared student. A synthetic fixture is provided under
  `examples/freebase/`.
- [Method and implementation](METHOD_ALIGNMENT.md): equations, modules and
  adapter semantics.

Use `python -m experiment_tools.fpdkg_v2.train_student --help` for the shared
student's training options. Unscored questions can contribute answer supervision;
missing teacher scores never become heuristic LLM targets.

## API configuration

For the MetaQA scorer and optional verifier, copy
`src/experiment_tools/darekg_fpd/model_config.example.json` to a local
configuration, set `FPDKG_MODEL_CONFIG` to that file, and set the API-key
environment variable named by the configuration. The example uses
`OPENAI_API_KEY`. Select an available teacher model explicitly and record its
version with the score cache.

The Freebase program scorer accepts `--model`, `--api-base` and its API-key
environment variable directly. See its workflow for the scoring command.

API scoring and enabled verification send question/candidate evidence to the
configured provider and incur usage charges. Keep keys in local environment
variables; do not commit credentials or private configurations.

## Optional verification

The generic evaluator exports `qid`, `question`, `candidates` and `scores` for the
verifier. Without `--enable-api`, selection returns student top-1 and makes no API
call.

```powershell
python tools/verify_candidates.py calibrate --dev-predictions runs/dev/dev_predictions.jsonl --budget 0.1 --output runs/verification.json
python tools/verify_candidates.py select --predictions runs/test/test_predictions.jsonl --output runs/top1.jsonl
python tools/verify_candidates.py select --predictions runs/test/test_predictions.jsonl --calibration runs/verification.json --top-k 5 --enable-api --output runs/verified.jsonl
```

Calibrate the threshold on development predictions and freeze it for test. Tied
margins are handled conservatively, so the test trigger rate can differ from the
development budget. Out-of-pool IDs, malformed responses and API errors fall back
to student top-1. Verification never executes a new answer, program or path.

## Included materials and limits

The repository contains source, offline tests, synthetic examples and dependency
constraints. Benchmark datasets, original experiment configurations, trained
weights and teacher caches are not included. Example schedules and budgets are
functional defaults; benchmark reproduction requires the corresponding data and
run configurations. The Freebase reference adapter's grammar and KG scope are
documented separately.

No source-code license grant is included. Dataset and model use remains subject
to their providers' terms.
