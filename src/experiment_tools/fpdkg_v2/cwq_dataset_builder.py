from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .freebase_contract import canonical_unit_key, stable_unique
from .freebase_reference import finite_score


TARGET_FIELDS = {
    "answer_only": None,
    "hard_top1_llm": "fpd_llm_hard_target",
    "uniform_successful_trajectories": "fpd_uniform_target",
    "heuristic_posterior": "fpd_posterior_target",
    "llm_soft_posterior": "fpd_gpt55_target",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm_relation(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def candidate_paths(candidate: dict[str, Any], max_paths: int) -> list[tuple[str, ...]]:
    output = []
    for record in (candidate.get("records") or [])[:max_paths]:
        chain = tuple(norm_relation(rel) for rel in record.get("relations") or [] if norm_relation(rel))
        if chain and chain not in output:
            output.append(chain)
    for key in ("template_relations", "relations"):
        chain = tuple(norm_relation(rel) for rel in candidate.get(key) or [] if norm_relation(rel))
        if chain and chain not in output:
            output.append(chain)
    return output[:max_paths]


def candidate_id(candidate: dict[str, Any]) -> str:
    raw = str(candidate.get("candidate_id") or candidate.get("sparql") or candidate.get("path_text") or "")
    if not raw:
        raw = canonical_unit_key(candidate)[0]
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def score_trajectory_id(qid: str, candidate: dict[str, Any], rank: int) -> str:
    source_candidate_id = str(
        candidate.get("candidate_id")
        or candidate.get("template_qid")
        or f"{qid}::c{rank}"
    )
    return f"{qid}::{source_candidate_id}"


def load_strict_llm_scores(path: Path) -> tuple[dict[str, float], dict[str, Any]]:
    grouped_scores: dict[str, list[float]] = defaultdict(list)
    rows = fallback_rows = invalid_rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            if bool(row.get("fallback_to_heuristic")):
                fallback_rows += 1
                continue
            try:
                raw_score = row.get("llm_semantic_score")
                if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                    raise ValueError("Score must be a JSON number")
                score = float(raw_score)
            except (TypeError, ValueError):
                invalid_rows += 1
                continue
            if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                invalid_rows += 1
                continue
            grouped_scores[str(row["trajectory_id"])].append(score)
    if fallback_rows or invalid_rows:
        raise ValueError(
            "strict LLM score input contains fallback or invalid rows: "
            f"fallback={fallback_rows}, invalid={invalid_rows}"
        )
    if any(max(values) - min(values) > 1e-12 for values in grouped_scores.values()):
        raise ValueError("Conflicting cached scalar scores for one trajectory")
    scores = {
        trajectory_id: sum(values) / len(values)
        for trajectory_id, values in grouped_scores.items()
    }
    duplicate_ids = sum(len(values) > 1 for values in grouped_scores.values())
    conflicting_duplicate_ids = sum(
        len(values) > 1 and max(values) - min(values) > 1e-12
        for values in grouped_scores.values()
    )
    return scores, {
        "score_file_rows": rows,
        "usable_llm_scores": len(scores),
        "fallback_rows": fallback_rows,
        "invalid_rows": invalid_rows,
        "duplicate_trajectory_ids": duplicate_ids,
        "conflicting_duplicate_trajectory_ids": conflicting_duplicate_ids,
        "duplicate_merge": "arithmetic_mean_by_trajectory_id",
        "maximum_conflicting_score_range": max(
            (max(values) - min(values) for values in grouped_scores.values() if len(values) > 1),
            default=0.0,
        ),
    }


def softmax(values: list[float], temperature: float) -> list[float]:
    if not values:
        return []
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    tau = float(temperature)
    scaled = [value / tau for value in values]
    peak = max(scaled)
    weights = [math.exp(value - peak) for value in scaled]
    total = sum(weights)
    return [weight / total for weight in weights]


def attach_strict_llm_targets(
    examples: list[dict[str, Any]], scores: dict[str, float], temperature: float
) -> dict[str, Any]:
    visible_questions = supported_questions = 0
    scored_positive_candidates = 0
    for example in examples:
        qid = str(example["qid"])
        candidates = stable_unique(list(example.get("candidates") or []), candidate_id)
        example["candidates"] = candidates
        scored: list[tuple[int, float]] = []
        has_positive = False
        for rank, candidate in enumerate(candidates):
            candidate["fpd_gpt55_target"] = 0.0
            candidate["fpd_llm_hard_target"] = 0.0
            if not int(candidate.get("label") or 0):
                continue
            has_positive = True
            score = scores.get(score_trajectory_id(qid, candidate, rank))
            if finite_score(score) is not None:
                scored.append((rank, score))
        visible_questions += int(has_positive)
        if not scored:
            continue
        supported_questions += 1
        scored_positive_candidates += len(scored)
        posterior = softmax([score for _, score in scored], temperature)
        for (rank, score), probability in zip(scored, posterior):
            candidates[rank]["fpd_gpt55_score"] = score
            candidates[rank]["fpd_gpt55_target"] = probability
        best_rank = max(scored, key=lambda item: (item[1], -item[0]))[0]
        candidates[best_rank]["fpd_llm_hard_target"] = 1.0
    return {
        "answer_visible_questions": visible_questions,
        "llm_supported_questions": supported_questions,
        "llm_support_rate_among_visible": supported_questions / max(1, visible_questions),
        "scored_positive_candidates": scored_positive_candidates,
        "temperature": temperature,
    }


def candidate_text(candidate: dict[str, Any]) -> str:
    relations = []
    for chain in candidate_paths(candidate, 12):
        for relation in chain:
            if relation not in relations:
                relations.append(relation)
    paths = [str(record.get("path_text") or "") for record in (candidate.get("records") or [])[:6] if record.get("path_text")]
    values = [str(value) for value in (candidate.get("first_values") or [])[:8]]
    return (
        f"source: {candidate.get('source') or ''}; pattern: {candidate.get('pattern') or candidate.get('template_type') or ''}; "
        f"relations: {' ; '.join(relations[:12])}; paths: {' ; '.join(paths)}; "
        f"answers: {' ; '.join(values)}; binding count: {candidate.get('binding_count', 0)}; "
        f"candidate rank: {candidate.get('candidate_rank', 0)}; deployable score: {candidate.get('deployable_score', 0)}"
    )[:2200]


def posterior_target(candidate: dict[str, Any], variant: str) -> float:
    field = TARGET_FIELDS[variant]
    if field is None:
        return 0.0
    return max(0.0, float(candidate.get(field) or 0.0))


def build_frontier_rows(
    examples: list[dict[str, Any]], variant: str, max_paths: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output = []
    posterior_qids = 0
    projected_qids = 0
    projection_coverages: list[float] = []
    for example in examples:
        qid = str(example["qid"])
        candidates = stable_unique(list(example.get("candidates") or []), candidate_id)
        total_target = sum(posterior_target(candidate, variant) for candidate in candidates)
        if total_target <= 0:
            continue
        posterior_qids += 1
        support: dict[tuple[str, ...], set[str]] = defaultdict(set)
        joint: dict[tuple[str, ...], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for candidate in candidates:
            paths = candidate_paths(candidate, max_paths)
            for chain in paths:
                for depth, action in enumerate(chain):
                    support[chain[:depth]].add(action)
            target = posterior_target(candidate, variant) / total_target
            if target <= 0 or not paths:
                continue
            path_mass = target / len(paths)
            for chain in paths:
                step_mass = path_mass / len(chain)
                for depth, action in enumerate(chain):
                    joint[chain[:depth]][action] += step_mass
        state_total = sum(sum(actions.values()) for actions in joint.values())
        projection_coverages.append(min(1.0, max(0.0, state_total)))
        if state_total <= 0:
            continue
        projected_qids += 1
        question = str(example.get("question") or "")
        for prefix in sorted(joint):
            raw_mass = sum(joint[prefix].values())
            if raw_mass <= 0:
                continue
            state_id = qid + "||" + ("root" if not prefix else " / ".join(prefix))
            for action in sorted(support[prefix]):
                output.append(
                    {
                        "qid": qid,
                        "state_id": state_id,
                        "question": question,
                        "state_text": f"question type: {example.get('type') or ''}; depth: {len(prefix)}; path: {' / '.join(prefix) if prefix else 'root'}",
                        "action_text": f"relation: {action}",
                        "target": joint[prefix].get(action, 0.0) / raw_mass,
                        "state_mass": raw_mass / max(state_total, 1e-12),
                        "state_depth": len(prefix),
                    }
                )
    return output, {
        "frontier_rows": len(output),
        "frontier_states": len({row["state_id"] for row in output}),
        "frontier_qids": projected_qids,
        "posterior_supported_qids": posterior_qids,
        "frontier_projection_attempted_qids": len(projection_coverages),
        "avg_frontier_projection_coverage": sum(projection_coverages) / max(1, len(projection_coverages)),
        "min_frontier_projection_coverage": min(projection_coverages, default=0.0),
        "fully_supported_frontier_qids": sum(value >= 1.0 - 1e-9 for value in projection_coverages),
        "action_level": "relation-level over executable candidate programs",
    }


def build_candidate_rows(
    examples: list[dict[str, Any]], variant: str, max_candidates: int | None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    output = []
    visible = posterior_supported = 0
    for example in examples:
        candidates = stable_unique(list(example.get("candidates") or []), candidate_id)
        original_target_total = sum(posterior_target(candidate, variant) for candidate in candidates)
        if max_candidates and len(candidates) > max_candidates:
            candidates = candidates[:max_candidates]
        target_total = sum(posterior_target(candidate, variant) for candidate in candidates)
        positive_count = sum(bool(candidate.get("label")) for candidate in candidates)
        visible += int(positive_count > 0)
        posterior_supported += int(target_total > 0)
        for rank, candidate in enumerate(candidates, start=1):
            is_gold = bool(int(candidate.get("label") or 0))
            output.append(
                {
                    "qid": str(example["qid"]),
                    "question": str(example.get("question") or ""),
                    "candidate_id": candidate_id(candidate),
                    "candidate_text": candidate_text(candidate),
                    "posterior_target": posterior_target(candidate, variant) / target_total if target_total > 0 else 0.0,
                    "posterior_coverage": target_total / original_target_total if original_target_total > 0 else 0.0,
                    "answer_target": 1.0 / positive_count if is_gold and positive_count else 0.0,
                    "is_gold_answer": is_gold,
                    "candidate_rank": rank,
                    "source_hop_diagnostic": 0,
                }
            )
    return output, {
        "questions": len(examples),
        "candidate_rows": len(output),
        "avg_candidates": len(output) / max(1, len(examples)),
        "candidate_visibility": visible / max(1, len(examples)),
        "posterior_supported_questions": posterior_supported,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-cache", type=Path, required=True)
    parser.add_argument("--dev-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=sorted(TARGET_FIELDS), required=True)
    parser.add_argument("--max-paths-per-candidate", type=int, default=8)
    parser.add_argument("--max-train-candidates", type=int, default=900)
    parser.add_argument("--max-dev-candidates", type=int, default=900)
    parser.add_argument("--reuse-eval-dir", type=Path)
    parser.add_argument("--llm-scores-jsonl", type=Path)
    parser.add_argument("--llm-temperature", type=float, default=0.5)
    parser.add_argument("--require-llm-score-for-visible", action="store_true")
    args = parser.parse_args()

    if args.max_train_candidates != args.max_dev_candidates:
        raise ValueError("Use the same candidate budget for training and evaluation")
    train = read_jsonl(args.train_cache)
    llm_score_summary = None
    llm_target_summary = None
    if args.llm_scores_jsonl:
        scores, llm_score_summary = load_strict_llm_scores(args.llm_scores_jsonl)
        llm_target_summary = attach_strict_llm_targets(train, scores, args.llm_temperature)
        if args.require_llm_score_for_visible and (
            llm_target_summary["llm_supported_questions"]
            != llm_target_summary["answer_visible_questions"]
        ):
            raise RuntimeError(
                "strict LLM posterior does not cover every answer-visible training question: "
                f"{llm_target_summary}"
            )
    elif args.variant in {"llm_soft_posterior", "hard_top1_llm"}:
        raise ValueError(f"--llm-scores-jsonl is required for {args.variant}")
    frontier_rows, frontier_summary = build_frontier_rows(train, args.variant, args.max_paths_per_candidate)
    train_rows, train_summary = build_candidate_rows(train, args.variant, args.max_train_candidates)
    if args.reuse_eval_dir:
        reused = json.loads((args.reuse_eval_dir / "cwq_v2_dataset_summary.json").read_text())
        dev_rows = None
        dev_summary = reused["dev"]
    else:
        dev = read_jsonl(args.dev_cache)
        dev_rows, dev_summary = build_candidate_rows(dev, args.variant, args.max_dev_candidates)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "train_frontier_rows.jsonl", frontier_rows)
    write_jsonl(args.output_dir / "dev_frontier_rows.jsonl", [])
    write_jsonl(args.output_dir / "train_candidate_rows.jsonl", train_rows)
    if args.reuse_eval_dir:
        os.link(args.reuse_eval_dir / "dev_candidate_rows.jsonl", args.output_dir / "dev_candidate_rows.jsonl")
    else:
        write_jsonl(args.output_dir / "dev_candidate_rows.jsonl", dev_rows or [])
    write_json(
        args.output_dir / "cwq_v2_dataset_summary.json",
        {
            "dataset": "CWQ",
            "variant": args.variant,
            "max_train_candidates": args.max_train_candidates,
            "max_dev_candidates": args.max_dev_candidates,
            "frontier": frontier_summary,
            "train": train_summary,
            "dev": dev_summary,
            "paper_scope": "official full dev (3519); hidden test labels unavailable",
            "reused_eval_rows_from": str(args.reuse_eval_dir) if args.reuse_eval_dir else None,
            "llm_score_file": str(args.llm_scores_jsonl) if args.llm_scores_jsonl else None,
            "llm_score_summary": llm_score_summary,
            "llm_target_summary": llm_target_summary,
        },
    )


if __name__ == "__main__":
    main()
