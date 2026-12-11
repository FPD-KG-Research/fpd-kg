from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

from .metaqa_backend import (
    MetaQABoundedActionGenerator,
    MetaQAGraph,
    MetaQAExample,
    read_examples,
)
from .metaqa_dataset_builder import action_text, spread_sample, state_text
from .metaqa_candidates import CandidateEvidence, build_candidate_pool
from .schema import Action, VisibleState
from .student_model import FPDKGStudent


@dataclass(frozen=True, slots=True)
class BeamPath:
    current_entity_id: str
    path_actions: tuple[Action, ...]
    path_entity_ids: tuple[str, ...]
    log_policy_score: float


@dataclass(frozen=True, slots=True)
class RolloutCandidate:
    candidate_id: str
    path_actions: tuple[Action, ...]
    path_entity_ids: tuple[str, ...]
    log_policy_score: float

    @property
    def candidate_text(self) -> str:
        return CandidateEvidence(self.candidate_id, self.path_actions,
                                 self.path_entity_ids, self.log_policy_score).evidence_text


def load_examples(
    roots: dict[int, Path],
    *,
    split: str,
    limit_per_hop: int,
) -> list[MetaQAExample]:
    examples = []
    for hop in (1, 2, 3):
        path = roots[hop] / f"{hop}-hop" / "vanilla" / f"qa_{split}.txt"
        examples.extend(
            spread_sample(
                read_examples(path, split=split, source_hop=hop),
                limit_per_hop,
            )
        )
    return examples


@torch.no_grad()
def score_pairs(
    model: FPDKGStudent,
    tokenizer: Any,
    *,
    head: str,
    questions: list[str],
    evidence: list[str],
    device: torch.device,
    max_length: int,
    batch_size: int,
) -> np.ndarray:
    outputs = []
    for start in range(0, len(questions), batch_size):
        encoded = tokenizer(
            questions[start : start + batch_size],
            evidence[start : start + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        model_inputs = {
            key: value.to(device)
            for key, value in encoded.items()
            if key in {"input_ids", "attention_mask", "token_type_ids"}
        }
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            logits = model(head=head, **model_inputs)
        outputs.append(logits.float().cpu().numpy())
    return np.concatenate(outputs) if outputs else np.zeros((0,), dtype=np.float32)


def _prefer_candidate(new: RolloutCandidate, old: RolloutCandidate) -> bool:
    return (
        new.log_policy_score,
        -len(new.path_actions),
        tuple(action.action_id for action in new.path_actions),
    ) > (
        old.log_policy_score,
        -len(old.path_actions),
        tuple(action.action_id for action in old.path_actions),
    )


def compute_ranking_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    hits_at_1 = hits_at_3 = hits_at_10 = mrr = visible = 0.0
    for row in rows:
        best = row["best_gold_rank_eval_only"]
        if best is None:
            continue
        visible += 1
        hits_at_1 += int(best <= 1)
        hits_at_3 += int(best <= 3)
        hits_at_10 += int(best <= 10)
        mrr += 1.0 / best
    n = max(1, len(rows))
    return {
        "H@1": hits_at_1 / n,
        "H@3": hits_at_3 / n,
        "H@10": hits_at_10 / n,
        "MRR": mrr / n,
        "Candidate Visibility": visible / n,
        "Conditional H@1": hits_at_1 / max(1.0, visible),
    }


def rollout_candidates(
    example: MetaQAExample,
    generator: MetaQABoundedActionGenerator,
    model: FPDKGStudent,
    tokenizer: Any,
    *,
    device: torch.device,
    max_depth: int,
    beam_width: int,
    candidate_budget: int,
    max_length: int,
    score_batch_size: int,
    frontier_policy: str,
) -> tuple[list[RolloutCandidate], dict[str, Any]]:
    if min(max_depth, beam_width, candidate_budget, max_length, score_batch_size) <= 0:
        raise ValueError("All rollout budgets must be positive")
    if frontier_policy == "fixed":
        fixed, audit = build_candidate_pool(
            example, generator, max_depth=max_depth,
            beam_width=beam_width, candidate_budget=candidate_budget,
        )
        return [RolloutCandidate(c.candidate_id, c.path_actions, c.path_entity_ids, c.generator_score)
                for c in fixed], {
            "scored_states": 0, "scored_actions": 0,
            "full_edge_actions": audit.full_edge_actions,
            "retained_edge_actions": audit.retained_edge_actions,
            "candidate_count": len(fixed), "adapter": "fixed_pool_auxiliary_frontier",
        }
    # Optional research mode: this model-dependent support requires rebuilding
    # training targets for that policy before claiming matched adapter budgets.
    beam = [
        BeamPath(
            current_entity_id=topic,
            path_actions=(),
            path_entity_ids=(topic,),
            log_policy_score=0.0,
        )
        for topic in example.topic_entity_ids
    ]
    best_candidates: dict[str, RolloutCandidate] = {}
    scored_states = 0
    scored_actions = 0
    full_edge_actions = 0
    retained_edge_actions = 0

    for depth in range(max_depth + 1):
        states: list[VisibleState] = []
        action_sets = []
        for path in beam:
            action_set = generator.generate(
                question=example.question,
                frontier_entity_ids=(path.current_entity_id,),
                visited_entity_ids=set(path.path_entity_ids),
            )
            if depth == max_depth:
                from .metaqa_backend import BoundedActionSet
                action_set = BoundedActionSet((Action.stop(),), 0, 0)
            action_sets.append(action_set)
            full_edge_actions += action_set.full_edge_count
            retained_edge_actions += action_set.retained_edge_count
            states.append(
                VisibleState(
                    qid=example.qid,
                    depth=depth,
                    frontier_entity_ids=(path.current_entity_id,),
                    path_actions=path.path_actions,
                    available_actions=action_set.actions,
                )
            )
        if not states:
            break

        flat_questions = []
        flat_evidence = []
        group_sizes = []
        for state, action_set in zip(states, action_sets):
            group_sizes.append(len(action_set.actions))
            for action in action_set.actions:
                flat_questions.append(example.question)
                flat_evidence.append(f"{state_text(state)}; {action_text(action)}")
        if frontier_policy == "student":
            logits = score_pairs(
                model,
                tokenizer,
                head="frontier",
                questions=flat_questions,
                evidence=flat_evidence,
                device=device,
                max_length=max_length,
                batch_size=score_batch_size,
            )
        elif frontier_policy == "fixed":
            fixed_scores = []
            for action_set in action_sets:
                for action in action_set.actions:
                    if action.kind == "stop":
                        fixed_scores.append(0.0)
                    else:
                        relation_score, target_score, _ = generator.deployment_score(
                            example.question, action
                        )
                        fixed_scores.append(relation_score + target_score)
            logits = np.asarray(fixed_scores, dtype=np.float32)
        else:
            raise ValueError(f"Unknown frontier policy: {frontier_policy}")
        scored_states += len(states)
        scored_actions += len(logits)

        children: list[BeamPath] = []
        offset = 0
        for path, action_set, size in zip(beam, action_sets, group_sizes):
            group_logits = torch.from_numpy(logits[offset : offset + size])
            log_probs = torch.log_softmax(group_logits, dim=0).numpy()
            offset += size
            for action, log_probability in zip(action_set.actions, log_probs):
                if action.kind == "stop":
                    candidate = RolloutCandidate(
                        path.current_entity_id, path.path_actions, path.path_entity_ids,
                        path.log_policy_score + float(log_probability),
                    )
                    old = best_candidates.get(candidate.candidate_id)
                    if old is None or _prefer_candidate(candidate, old):
                        best_candidates[candidate.candidate_id] = candidate
                    continue
                child = BeamPath(
                    current_entity_id=action.target_id,
                    path_actions=path.path_actions + (action,),
                    path_entity_ids=path.path_entity_ids + (action.target_id,),
                    log_policy_score=path.log_policy_score + float(log_probability),
                )
                children.append(child)

        children.sort(
            key=lambda row: (
                -row.log_policy_score,
                len(row.path_actions),
                tuple(action.action_id for action in row.path_actions),
            )
        )
        beam = children[:beam_width]
        if not beam:
            break

    candidates = sorted(
        best_candidates.values(),
        key=lambda row: (
            -row.log_policy_score,
            len(row.path_actions),
            row.candidate_id,
        ),
    )[:candidate_budget]
    return candidates, {
        "scored_states": scored_states,
        "scored_actions": scored_actions,
        "full_edge_actions": full_edge_actions,
        "retained_edge_actions": retained_edge_actions,
        "candidate_count": len(candidates),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-1hop", required=True, type=Path)
    parser.add_argument("--root-2hop", required=True, type=Path)
    parser.add_argument("--root-3hop", required=True, type=Path)
    parser.add_argument("--kb", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument("--limit-per-hop", type=int, default=100)
    parser.add_argument("--edge-budget", type=int, default=16)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--beam-width", type=int, default=64)
    parser.add_argument("--candidate-budget", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument(
        "--frontier-policy", choices=["student", "fixed"], default="fixed"
    )
    parser.add_argument("--paper-status", default="CORRECTED_IMPLEMENTATION_NOT_REPORTED_RESULT")
    parser.add_argument("--allow-experimental-policy", action="store_true", help="Acknowledge student-dependent pools differ from the fixed training adapter")
    args = parser.parse_args()

    if args.frontier_policy == "student" and not args.allow_experimental_policy:
        parser.error("Student rollout is experimental; use fixed for matched training/inference support, or explicitly set --allow-experimental-policy.")

    config_path = args.checkpoint.parent / "training_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if args.frontier_policy == "fixed":
            adapter = config.get("adapter_config", {})
            for key in ("edge_budget", "max_depth", "beam_width", "candidate_budget"):
                if key in adapter and adapter[key] != getattr(args, key):
                    parser.error(f"Inference {key} differs from the training adapter: {getattr(args, key)} != {adapter[key]}")
        if config.get("max_length", args.max_length) != args.max_length:
            parser.error("Inference max_length differs from training_config.json")

    roots = {1: args.root_1hop, 2: args.root_2hop, 3: args.root_3hop}
    examples = load_examples(
        roots,
        split=args.split,
        limit_per_hop=args.limit_per_hop,
    )
    graph = MetaQAGraph(args.kb)
    generator = MetaQABoundedActionGenerator(
        graph,
        edge_budget=args.edge_budget,
        bidirectional=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FPDKGStudent(args.model_name, local_files_only=True).to(device)
    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    predictions = []
    audits = []
    started = time.time()
    for index, example in enumerate(examples, start=1):
        query_started = time.time()
        candidates, audit = rollout_candidates(
            example,
            generator,
            model,
            tokenizer,
            device=device,
            max_depth=args.max_depth,
            beam_width=args.beam_width,
            candidate_budget=args.candidate_budget,
            max_length=args.max_length,
            score_batch_size=args.score_batch_size,
            frontier_policy=args.frontier_policy,
        )
        questions = [example.question] * len(candidates)
        candidate_scores = score_pairs(
            model,
            tokenizer,
            head="candidate",
            questions=questions,
            evidence=[candidate.candidate_text for candidate in candidates],
            device=device,
            max_length=args.max_length,
            batch_size=args.score_batch_size,
        )
        ranked = sorted(
            zip(candidates, candidate_scores),
            key=lambda item: (-float(item[1]), item[0].candidate_id),
        )
        gold = set(example.gold_answer_ids)
        all_gold_ranks = [
            rank
            for rank, (candidate, _score) in enumerate(ranked, start=1)
            if candidate.candidate_id in gold
        ]
        predictions.append(
            {
                "qid": example.qid,
                "question": example.question,
                "source_hop_diagnostic": example.source_hop,
                "gold_answer_ids_eval_only": list(example.gold_answer_ids),
                "candidate_count": len(ranked),
                # Stable, label-free verifier input; evaluation diagnostics below
                # must never be included in the verifier prompt.
                "candidates": [
                    {"candidate_id": candidate.candidate_id,
                     "candidate_text": candidate.candidate_text,
                     "denotation": [candidate.candidate_id]}
                    for candidate, _score in ranked
                ],
                "scores": [float(score) for _candidate, score in ranked],
                "candidate_visible_eval_only": bool(all_gold_ranks),
                "best_gold_rank_eval_only": min(all_gold_ranks) if all_gold_ranks else None,
                "predictions": [
                    {
                        "rank": rank,
                        "candidate_id": candidate.candidate_id,
                        "score": float(score),
                        "log_policy_score": candidate.log_policy_score,
                        "is_gold_answer_eval_only": candidate.candidate_id in gold,
                    }
                    for rank, (candidate, score) in enumerate(ranked[:10], start=1)
                ],
            }
        )
        audit["latency_ms"] = 1000.0 * (time.time() - query_started)
        audits.append(audit)
        if index % 25 == 0:
            print(json.dumps({"evaluated": index, "elapsed_s": round(time.time() - started, 2)}), flush=True)

    overall = compute_ranking_metrics(predictions)
    by_hop = {
        str(hop): compute_ranking_metrics(
            [row for row in predictions if row["source_hop_diagnostic"] == hop]
        )
        for hop in (1, 2, 3)
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"metaqa_{args.split}_rollout_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    elapsed = time.time() - started
    latency_ms = np.asarray([row["latency_ms"] for row in audits], dtype=np.float64)
    summary = {
        "verdict": "FPDKG_V2_METAQA_ZERO_API_POLICY_ROLLOUT_COMPLETE",
        "paper_status": args.paper_status,
        "split": args.split,
        "question_count": len(predictions),
        "config": {
            "edge_budget": args.edge_budget,
            "max_depth": args.max_depth,
            "beam_width": args.beam_width,
            "candidate_budget": args.candidate_budget,
            "hop_label_as_model_feature": False,
            "frontier_policy": args.frontier_policy,
            "api_calls_per_query": 0.0,
        },
        "overall_micro": overall,
        "by_hop_diagnostic": by_hop,
        "rollout_audit": {
            "avg_scored_states": sum(row["scored_states"] for row in audits) / max(1, len(audits)),
            "avg_scored_actions": sum(row["scored_actions"] for row in audits) / max(1, len(audits)),
            "avg_candidates": sum(row["candidate_count"] for row in audits) / max(1, len(audits)),
        },
        "elapsed_s": elapsed,
        "observed_latency_ms_per_query": 1000.0 * elapsed / max(1, len(predictions)),
        "latency": {
            "mean_ms": float(latency_ms.mean()) if len(latency_ms) else 0.0,
            "p50_ms": float(np.percentile(latency_ms, 50)) if len(latency_ms) else 0.0,
            "p95_ms": float(np.percentile(latency_ms, 95)) if len(latency_ms) else 0.0,
            "serial_qps": len(predictions) / elapsed if elapsed > 0 else 0.0,
            "scope": (
                "per-query bounded KG expansion, feature construction, frontier scoring, "
                "candidate scoring, and ranking; excludes entity linking, model loading, "
                "dataset loading, and offline LLM scoring"
            ),
        },
        "latency_status": "observed batch-size-one policy-rollout latency",
    }
    (out / f"metaqa_{args.split}_rollout_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
