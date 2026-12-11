# Method and implementation

The implementation follows the manuscript's bounded executable-trajectory,
frontier-posterior and terminal-posterior objectives in Equations (1)-(7).
Module paths below are relative to `src/experiment_tools/`.

| Method component | Implementation | Behavior |
|---|---|---|
| Eq. (1), exact execution deduplication | `fpdkg_v2/canonicalize.py` | Execution identity uses the complete decision sequence and denotation; canonical scoring units are represented separately. |
| Eq. (2), trajectory posterior | `fpdkg_v2/posterior.py` | Normalize one score per canonical unit, then divide its mass among realizations. Conflicting scores for one unit are rejected. |
| Eq. (3), retained decision mass | `fpdkg_v2/projector.py` | Project onto independently constructed deployment supports. Each unmappable decision loses its `1/L` share; retain the question-level mass `rho`. |
| Eq. (4), frontier targets | `fpdkg_v2/projector.py`, `fpdkg_v2/losses.py` | Normalize actions within each state and state weights within each question. Frontier batches contain complete questions. |
| Eq. (5), terminal targets | `fpdkg_v2/projector.py` | Attribute each trajectory's mass across its complete terminal outputs onto existing candidates and retain represented mass `kappa`. |
| Eq. (6)-(7), joint training | `fpdkg_v2/losses.py`, `fpdkg_v2/metaqa_train_smoke.py` | Sample and average the frontier, terminal-posterior and answer objectives over their separate question subsets. |
| Shared student | `fpdkg_v2/student_model.py`, `fpdkg_v2/train_student.py` | A shared BERT encoder supports separate frontier and candidate scoring heads. |
| Offline scoring | `darekg_fpd/fpd_llm_path_scorer.py`, `fpdkg_v2/score_reference_programs.py` | Accept finite JSON numeric scores in `[0,1]`, excluding strings and booleans; retain score provenance and cache identity. |
| Selective verification | `darekg_fpd/fpd_low_api_verifier.py`, `tools/verify_candidates.py` | Calibrate the margin threshold on development data, freeze it for test, and restrict selection to existing top-K candidate IDs. |

Missing or invalid teacher scores produce no LLM-derived target. Questions with
answer labels can still contribute answer supervision. Heuristic, uniform and
hard-posterior targets are separate ablation choices. Invalid verifier responses
and API failures return the student top-1 result.

## Adapter semantics

**MetaQA.** Executable directed paths include STOP and retain relation direction.
Canonical scoring preserves topic binding and ordered relations, with evidence
collected from the corresponding path realizations. Candidate construction and
inference use the same question/KG/budget-only pool. The default student uses
frontier supervision as an auxiliary objective and the candidate head for final
ranking. See [MetaQA](METAQA.md).

**Freebase reference.** The local adapter enumerates a bounded pool of complete
ordered programs. Each serialized program is one scoring unit and one terminal
candidate; structurally different programs remain separate even if their
denotations coincide. Canonical multiplicity is therefore one and terminal
attribution is identity. Mining from this same frozen pool makes represented
terminal mass one when scored successful programs exist, and zero otherwise.
The general projector also supports nontrivial multiplicity and partial retained
mass. See [the supported grammar and inputs](FREEBASE_REFERENCE.md).

The Freebase adapter requires a local triple snapshot and question-side
entity/literal linking. It does not provide a full Freebase service or complete
coverage of all CWQ/GrailQA logical forms. Benchmark datasets, trained weights,
teacher caches and original experiment configurations are not included.

## Validation scope

Offline tests cover mathematical invariants, synthetic graph execution, shared
model gradients, serialization, score validation and verifier constraints. They
do not establish the paper's benchmark results, costs or latency. Example budgets
and training schedules are functional settings; select research hyperparameters
on development data and keep them fixed for test.
