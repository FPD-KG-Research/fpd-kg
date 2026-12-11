# Freebase reference adapter

`freebase_reference.py` implements bounded executable-program enumeration,
offline posterior construction, frontier and terminal projection, and candidate
ranking over a supplied local KG snapshot. External Freebase data and
question-side entity/literal linking are required for benchmark use.
The repository does not include benchmark snapshots, trained weights or teacher
caches, and this adapter does not establish reproduction of the paper's results.

## Inputs

The reference adapter accepts a **local, relevant KG snapshot**, not a complete
Freebase dump. Each line of `triples.jsonl` has string fields `subject`, `relation`,
and `object`. IDs and literal lexemes are preserved exactly. Numeric operations
currently accept finite plain numeric literals, not Freebase typed RDF literals
or dates. Normalize such literals in a documented data-preparation step if needed.

Each question JSONL line contains:

```json
{"qid":"train-1","question":"Who lives in this city?","topic_entities":["city-id"],"linked_literals":[],"answers":["person-id"]}
```

`topic_entities` and `linked_literals` must come from question-side linking or
provided task inputs, never gold logical forms or gold answer types. Train/dev/test
question IDs must be disjoint. `answers` are used only after enumeration, for
training targets and evaluation labels; they may be omitted for deployment.

The supported program grammar is `ENTITY`, directional `JOIN`, binary `AND`,
`COUNT`, `ARGMAX`, `ARGMIN`, and numeric `LT`, `LE`, `GT`, `GE`. Nested structure,
relation direction, operation order, binding and scope are serialized explicitly.
The adapter does not implement a general SPARQL engine, temporal operators,
arbitrary unions, or every GrailQA/CWQ logical form. Extending the grammar changes
the adapter's search space and must be recorded with its fixed search budgets.

## Offline preparation and scoring

From the repository root, after installing the package:

```bash
python -m experiment_tools.fpdkg_v2.freebase_reference --triples examples/freebase/triples.jsonl --train examples/freebase/train.jsonl --dev examples/freebase/dev.jsonl --test examples/freebase/test.jsonl --output-dir runs/reference --max-depth 2 --beam-size 6 --max-candidates 20 --max-relations 6
```

The bundled fixture is **synthetic**, for checking functionality only. This command
does not call an LLM or train a model. It writes frozen pools, flat training rows,
and `score_requests.jsonl` for successful training programs. Without scores, it
produces answer targets and zero LLM-derived targets. It never substitutes hard
labels or heuristic scores for missing LLM scores.

To obtain real offline scores, set `OPENAI_API_KEY` locally and explicitly run:

```bash
python -m experiment_tools.fpdkg_v2.score_reference_programs --input runs/reference/score_requests.jsonl --output runs/reference/scores.jsonl --model YOUR_FIXED_TEACHER_MODEL
```

This is an optional, billable network command. The default endpoint is
`https://api.openai.com/v1`; `--api-base` accepts a compatible endpoint. No network
calls are made by preparation or student inference. The scorer transmits question
and executable program only, accepts finite JSON numbers in `[0,1]`, caches by model, endpoint,
question, unit ID and complete prompt, and omits rejected units. Re-running resumes
matching cache entries. The key is read from the environment and never written.

Repeat the preparation command with `--scores runs/reference/scores.jsonl` and
the **same budget flags**. Accepted score rows have `qid`, `unit_id`, and `score`.
The scorer also records model/protocol/cache provenance. Conflicting duplicate
scores are rejected. No development/test trajectory is sent for scoring.

## Training and inference

```bash
python -m experiment_tools.fpdkg_v2.train_student --dataset-dir runs/reference --output-dir runs/student --model-name models/bert-base-uncased --max-steps 50 --lambda-f 1 --lambda-p 1 --lambda-a 1
python -m experiment_tools.fpdkg_v2.generic_candidate_eval --candidate-rows runs/reference/test_candidate_rows.jsonl --checkpoint runs/student/student_state_dict.pt --model-name models/bert-base-uncased --expected-questions 1 --split test --output-dir runs/evaluation
```

Download the model as described in [installation](USAGE.md#install-and-check).
Fifty steps is a functional example schedule. For real data,
choose the schedule and temperatures using development data and freeze them
before testing. The same shared encoder has separate frontier and candidate heads.
The frontier policy is auxiliary in this adapter; deterministic bounded expansion
uses the question and KG, then the candidate head ranks executable programs.

Inference consumes only question/candidate text. `generic_candidate_eval` also
exports a label-free `candidates`/`scores` payload for optional constrained
verification. Supervision fields are used solely to compute metrics. Its timing
is explicitly **scoring only**, not end-to-end KG construction latency.

## Method correspondence

| Paper component | Reference implementation |
|---|---|
| Eq. (1), bounded executable successful trajectories | `enumerate_programs` freezes the pool; `make_rows` then tests denotation overlap |
| Canonicalization | Exact nested program serialization, with duplicate programs removed; no bag of relations |
| Eq. (2), canonical-unit posterior | One validated score per distinct program; softmax before decision projection |
| Eq. (3)-(4), frontier target | Each program spreads mass uniformly across its construction decisions; normalize actions within state and state masses within question |
| Eq. (5), terminal target | Identity attribution to the executable program candidate |
| Eq. (6)-(7), shared student and separate objectives | `train_student` delegates to the shared trainer and loss module |
| No teacher at inference | Frozen KG/budget construction plus candidate scoring; offline score cache is not loaded by evaluation |

Here canonical programs are enumerated once, so canonical-unit multiplicity is
one. Teacher mining uses the same bounded pool, so represented valid terminal
mass is one when any scored successful program exists (zero otherwise). These
are explicit special cases of the general equations. The core projector supports
nontrivial multiplicities and truncation; its tests cover those cases separately.

## External candidate pools

The `webqsp_dataset_builder`, `cwq_dataset_builder` and
`grailqa_dataset_builder` modules can import already constructed cache pools.
Their callers must supply question/KG-only pools and document how those pools
were generated. Gold answers may provide training/evaluation supervision only
after the pool has been frozen. These importers do not provide entity linking,
whole-Freebase retrieval or missing benchmark inputs.

## Ablation flags

Use identical frozen pools and budgets for all rows below. The trainer uses
`--lambda-f`, `--lambda-p`, and `--lambda-a` in the order shown.

| Variant | Adapter `--variant` | `(lambda_f, lambda_p, lambda_a)` |
|---|---|---|
| Answer only | `answer_only` | `(0, 0, 1)` |
| Answer + terminal posterior | `llm_soft_posterior` | `(0, 1, 1)` |
| Hard top-1 | `hard_top1_llm` | `(1, 0, 1)` |
| Uniform trajectories | `uniform_successful_trajectories` | `(1, 0, 1)` |
| Heuristic trajectories | `heuristic_posterior` | `(1, 0, 1)` |
| LLM soft frontier | `llm_soft_posterior` | `(1, 0, 1)` |
| Full FPD-KG objective | `llm_soft_posterior` | `(1, 1, 1)` |

The reference heuristic is token Jaccard overlap between question and serialized
program. It is never used to fill in rejected LLM scores. These are functional
example weights; select research weights on development data.
