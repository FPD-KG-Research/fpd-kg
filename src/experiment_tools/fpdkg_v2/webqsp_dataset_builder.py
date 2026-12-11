from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .freebase_contract import canonical_unit_key, stable_unique
from .freebase_reference import finite_score


VARIANTS = {
    "answer_only",
    "hard_top1_llm",
    "uniform_successful_trajectories",
    "heuristic_posterior",
    "llm_soft_posterior",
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
    text = str(value or "")
    return re.sub(r"\s+", " ", text).strip()


def candidate_id(candidate: dict[str, Any]) -> str:
    concrete = str(
        candidate.get("candidate_mid_or_literal")
        or candidate.get("mid")
        or candidate.get("id")
        or ""
    ).strip()
    source_id = str(candidate.get("candidate_id") or "").strip()
    answer = str(candidate.get("candidate_answer") or "").strip()
    if concrete:
        return concrete
    if source_id.startswith("cand_") and answer:
        return answer
    return source_id or answer


def trajectory_candidate_id(trajectory: dict[str, Any]) -> str:
    return candidate_id(trajectory)


def candidate_name(candidate: dict[str, Any]) -> str:
    return str(
        candidate.get("canonical_name")
        or candidate.get("name")
        or candidate.get("candidate_surface")
        or candidate.get("candidate_answer_name_or_text")
        or candidate.get("candidate_answer")
        or candidate_id(candidate)
    )


def candidate_text(candidate: dict[str, Any]) -> str:
    compact = str(candidate.get("compact_card_text") or candidate.get("compact_serialization_text") or "").strip()
    if compact:
        return compact
    relations = ", ".join(" / ".join(chain) for chain in candidate_paths(candidate, max_paths=3))
    return f"candidate: {candidate_name(candidate)}; relations: {relations}"


def parse_path(path: Any) -> tuple[str, ...]:
    parts = [part.strip() for part in str(path or "").split("|")]
    relation_blob = parts[3] if len(parts) > 3 else str(path or "")
    return tuple(rel for rel in (norm_relation(piece) for piece in relation_blob.split("/")) if rel)


def candidate_paths(candidate: dict[str, Any], max_paths: int) -> list[tuple[str, ...]]:
    output: list[tuple[str, ...]] = []
    for path in (candidate.get("path_evidence") or [])[:max_paths]:
        if not isinstance(path, dict):
            continue
        chain = tuple(
            relation
            for relation in (norm_relation(value) for value in path.get("relation_path") or [])
            if relation
        )
        if chain and chain not in output:
            output.append(chain)
    for path in (candidate.get("path_evidence_list") or [])[:max_paths]:
        chain = parse_path(path)
        if chain and chain not in output:
            output.append(chain)
    if not output:
        chain = tuple(norm_relation(x) for x in candidate.get("relation_sequence") or [] if norm_relation(x))
        if chain:
            output.append(chain)
    return output


def softmax(values: list[float], temperature: float) -> list[float]:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if not values:
        return []
    if any(not math.isfinite(v) for v in values):
        raise ValueError("Scores must be finite")
    peak = max(values)
    weights = [math.exp((value - peak) / temperature) for value in values]
    total = sum(weights)
    return [value / total for value in weights]


def relation_chain_class_key(row: dict[str, Any]) -> tuple[str, ...]:
    return canonical_unit_key(row)


def class_level_softmax_allocation(
    rows: list[dict[str, Any]],
    scores: list[float],
    temperature: float,
) -> list[float]:
    """Normalize relation-chain classes, then split class mass within each class."""
    if len(rows) != len(scores):
        raise ValueError("rows and scores must have the same length")
    if not rows:
        return []

    class_indices: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        class_indices[relation_chain_class_key(row)].append(index)

    class_keys = sorted(class_indices)
    if any(max(scores[i] for i in indices) - min(scores[i] for i in indices) > 1e-9
           for indices in class_indices.values()):
        raise ValueError("Conflicting scores for one canonical unit; rescore the unit once")
    class_scores = [
        sum(scores[index] for index in class_indices[key]) / len(class_indices[key])
        for key in class_keys
    ]
    class_probabilities = softmax(class_scores, temperature)
    probabilities = [0.0] * len(rows)
    for key, class_probability in zip(class_keys, class_probabilities):
        within_class_probability = class_probability / len(class_indices[key])
        for index in class_indices[key]:
            probabilities[index] = within_class_probability

    if abs(sum(probabilities) - 1.0) > 1e-9:
        raise AssertionError("Class-normalized trajectory posterior mass violation")
    return probabilities


def relation_chain_class_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    classes_by_qid: dict[str, dict[tuple[str, ...], int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        classes_by_qid[str(row.get("qid"))][relation_chain_class_key(row)] += 1
    sizes = [size for classes in classes_by_qid.values() for size in classes.values()]
    return {
        "normalization_unit": "relation_chain_class",
        "within_class_allocation": "uniform_over_canonical_candidate_specific_trajectories",
        "relation_chain_class_count": len(sizes),
        "multi_trajectory_class_count": sum(size > 1 for size in sizes),
        "max_trajectories_in_class": max(sizes, default=0),
        "questions_affected_by_class_multiplicity": sum(
            any(size > 1 for size in classes.values()) for classes in classes_by_qid.values()
        ),
    }


def canonicalize_scored_trajectories(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Collapse traces that are identical under the deployed relation representation."""
    groups: dict[tuple[str, tuple[str, ...], str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row.get("qid")),
            canonical_unit_key(row),
            trajectory_candidate_id(row),
        )
        groups[key].append(row)

    canonical: list[dict[str, Any]] = []
    score_conflicts = 0
    for duplicates in groups.values():
        record = copy.deepcopy(duplicates[0])
        record["source_candidate_id"] = record.get("candidate_id")
        record["candidate_id"] = trajectory_candidate_id(record)
        for field in ("llm_score", "heuristic_alignment_score"):
            values = [float(row[field]) for row in duplicates if finite_score(row.get(field)) is not None]
            if values:
                if max(values) - min(values) > 1e-9:
                    raise ValueError("Conflicting scores for exact duplicate trajectories")
                score_conflicts += int(max(values) - min(values) > 1e-9)
                record[field] = sum(values) / len(values)
        if finite_score(record.get("llm_score")) is None:
            record["llm_score"] = None
        record["canonical_multiplicity"] = len(duplicates)
        canonical.append(record)
    return canonical, {
        "input_rows": len(rows),
        "canonical_rows": len(canonical),
        "duplicates_removed": len(rows) - len(canonical),
        "groups_with_score_conflicts": score_conflicts,
    }


def trajectory_distribution(rows: list[dict[str, Any]], variant: str, temperature: float) -> list[float]:
    if not rows:
        return []
    if variant in {"llm_soft_posterior", "hard_top1_llm"}:
        valid = [i for i, row in enumerate(rows) if finite_score(row.get("llm_score")) is not None]
        if len(valid) != len(rows):
            values = trajectory_distribution([rows[i] for i in valid], variant, temperature) if valid else []
            mass = dict(zip(valid, values))
            return [mass.get(i, 0.0) for i in range(len(rows))]
    if variant == "uniform_successful_trajectories" or variant == "answer_only":
        return [1.0 / len(rows)] * len(rows)
    if variant == "hard_top1_llm":
        scores = [float(row["llm_score"]) for row in rows]
        best = max(range(len(rows)), key=lambda index: (scores[index], str(rows[index]["trajectory_id"])))
        return [1.0 if index == best else 0.0 for index in range(len(rows))]
    if variant == "heuristic_posterior":
        return class_level_softmax_allocation(
            rows,
            [float(row["heuristic_alignment_score"]) for row in rows],
            temperature,
        )
    if variant == "llm_soft_posterior":
        return class_level_softmax_allocation(
            rows,
            [float(row["llm_score"]) for row in rows],
            temperature,
        )
    raise ValueError(variant)


def gold_ids(record: dict[str, Any]) -> set[str]:
    output = set()
    for answer in record.get("gold_answers") or record.get("answers") or []:
        if isinstance(answer, dict):
            value = answer.get("mid") or answer.get("id") or answer.get("answer_id") or answer.get("name")
        else:
            value = answer
        if value is not None:
            output.add(str(value))
    return output


def build_frontier_rows(
    pool_rows: list[dict[str, Any]],
    trajectories: list[dict[str, Any]],
    variant: str,
    temperature: float,
    max_paths: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pool_by = {str(row["qid"]): row for row in pool_rows}
    trajectory_by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in trajectories:
        if row.get("successful"):
            trajectory_by[str(row["qid"])].append(row)

    output: list[dict[str, Any]] = []
    projected_qids = 0
    unsupported_action_mass = 0.0
    projection_coverages: list[float] = []
    for qid, successful in sorted(trajectory_by.items()):
        pool = pool_by.get(qid)
        if pool is None:
            projection_coverages.append(0.0)
            continue
        probabilities = trajectory_distribution(successful, variant, temperature)

        support: dict[tuple[str, ...], set[str]] = defaultdict(set)
        endpoint_names: dict[tuple[tuple[str, ...], str], list[str]] = defaultdict(list)
        for candidate in pool.get("candidates") or []:
            name = candidate_name(candidate)
            for chain in candidate_paths(candidate, max_paths):
                for depth, action in enumerate(chain):
                    prefix = chain[:depth]
                    support[prefix].add(action)
                    names = endpoint_names[(prefix, action)]
                    if name and name not in names and len(names) < 6:
                        names.append(name)

        joint: dict[tuple[str, ...], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for trajectory, probability in zip(successful, probabilities):
            chain = tuple(norm_relation(x) for x in trajectory.get("relations") or [] if norm_relation(x))
            if not chain:
                continue
            step_mass = probability / len(chain)
            for depth, action in enumerate(chain):
                prefix = chain[:depth]
                if action not in support.get(prefix, set()):
                    unsupported_action_mass += step_mass
                    continue
                joint[prefix][action] += step_mass

        question = str(pool.get("question") or successful[0].get("question") or "")
        topic = ", ".join(
            str(entity.get("name") or entity.get("mid") or "") if isinstance(entity, dict) else str(entity)
            for entity in pool.get("topic_entities") or []
        )
        state_mass_total = sum(sum(actions.values()) for actions in joint.values())
        projection_coverages.append(min(1.0, max(0.0, state_mass_total)))
        if state_mass_total <= 0:
            continue
        projected_qids += 1
        for prefix in sorted(joint):
            raw_mass = sum(joint[prefix].values())
            if raw_mass <= 0:
                continue
            state_id = qid + "||" + ("root" if not prefix else " / ".join(prefix))
            state_text = f"topic: {topic}; depth: {len(prefix)}; path: {' / '.join(prefix) if prefix else 'root'}"
            for action in sorted(support[prefix]):
                names = "; ".join(endpoint_names.get((prefix, action), []))
                output.append(
                    {
                        "qid": qid,
                        "state_id": state_id,
                        "question": question,
                        "state_text": state_text,
                        "action_text": f"relation: {action}; reachable candidates: {names}",
                        "target": joint[prefix].get(action, 0.0) / raw_mass,
                        "state_mass": raw_mass / state_mass_total,
                        "state_depth": len(prefix),
                        "action_relation": action,
                    }
                )

    action_counts = [
        len(support_actions)
        for qid, successful in sorted(trajectory_by.items())
        if (pool := pool_by.get(qid)) is not None
        for support_actions in _frontier_support_counts(pool, max_paths)
    ]
    return output, {
        "frontier_rows": len(output),
        "frontier_states": len({row["state_id"] for row in output}),
        "frontier_qids": projected_qids,
        "frontier_projection_attempted_qids": len(projection_coverages),
        "avg_frontier_projection_coverage": sum(projection_coverages) / max(1, len(projection_coverages)),
        "min_frontier_projection_coverage": min(projection_coverages, default=0.0),
        "fully_supported_frontier_qids": sum(value >= 1.0 - 1e-9 for value in projection_coverages),
        "unsupported_success_action_mass_before_projection": unsupported_action_mass,
        "avg_deployment_actions_per_state": sum(action_counts) / max(1, len(action_counts)),
        "max_deployment_actions_per_state": max(action_counts, default=0),
        "action_level": "relation-level (deployment pool lacks intermediate entity IDs)",
    }


def _frontier_support_counts(pool: dict[str, Any], max_paths: int) -> list[set[str]]:
    support: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for candidate in pool.get("candidates") or []:
        for chain in candidate_paths(candidate, max_paths):
            for depth, action in enumerate(chain):
                support[chain[:depth]].add(action)
    return list(support.values())


def build_candidate_rows(
    pool_rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    trajectories: list[dict[str, Any]] | None,
    variant: str,
    temperature: float,
    candidate_budget: int,
    max_rows_per_question: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records_by = {str(row["qid"]): row for row in records}
    trajectory_by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in trajectories or []:
        if row.get("successful"):
            trajectory_by[str(row["qid"])].append(row)

    output = []
    visible = posterior_supported = 0
    for pool in pool_rows:
        qid = str(pool["qid"])
        record = records_by.get(qid, {})
        gold = gold_ids(record)
        candidate_mass: dict[str, float] = defaultdict(float)
        successful = trajectory_by.get(qid, [])
        if successful:
            probabilities = trajectory_distribution(successful, variant, temperature)
            for trajectory, probability in zip(successful, probabilities):
                candidate_mass[trajectory_candidate_id(trajectory)] += probability
        candidates = stable_unique(list(pool.get("candidates") or []), candidate_id)[:candidate_budget]
        if max_rows_per_question and len(candidates) > max_rows_per_question:
            candidates = candidates[:max_rows_per_question]
        pool_ids = {candidate_id(candidate) for candidate in candidates}
        visible_gold = sorted(gold & pool_ids)
        visible += int(bool(visible_gold))
        answer_mass = 1.0 / len(visible_gold) if visible_gold else 0.0

        coverage = sum(candidate_mass.get(cid, 0.0) for cid in pool_ids)
        posterior_supported += int(coverage > 0)
        projected = {cid: mass / coverage for cid, mass in candidate_mass.items() if cid in pool_ids} if coverage > 0 else {}

        for rank, candidate in enumerate(candidates, start=1):
            cid = candidate_id(candidate)
            output.append(
                {
                    "qid": qid,
                    "question": str(pool.get("question") or record.get("question") or ""),
                    "candidate_id": cid,
                    "candidate_text": candidate_text(candidate),
                    "posterior_target": projected.get(cid, 0.0),
                    "posterior_coverage": coverage,
                    "answer_target": answer_mass if cid in visible_gold else 0.0,
                    "is_gold_answer": cid in gold,
                    "candidate_rank": rank,
                    "source_hop_diagnostic": 0,
                }
            )

    return output, {
        "questions": len(pool_rows),
        "candidate_rows": len(output),
        "avg_candidates": len(output) / max(1, len(pool_rows)),
        "candidate_visibility": visible / max(1, len(pool_rows)),
        "posterior_supported_questions": posterior_supported,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-pool", type=Path, required=True)
    parser.add_argument("--dev-pool", type=Path, required=True)
    parser.add_argument("--test-pool", type=Path, required=True)
    parser.add_argument("--train-records", type=Path, required=True)
    parser.add_argument("--dev-records", type=Path, required=True)
    parser.add_argument("--test-records", type=Path, required=True)
    parser.add_argument("--scored-trajectories", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--candidate-budget", type=int, default=300)
    parser.add_argument("--max-paths-per-candidate", type=int, default=8)
    parser.add_argument("--max-train-candidates", type=int, default=300)
    parser.add_argument("--reuse-eval-dir", type=Path)
    args = parser.parse_args()

    if args.max_train_candidates != args.candidate_budget:
        raise ValueError("Use the same candidate budget for training and evaluation")
    raw_trajectories = read_jsonl(args.scored_trajectories)
    trajectories, canonicalization = canonicalize_scored_trajectories(raw_trajectories)
    for row in trajectories:
        if args.variant in {"hard_top1_llm", "llm_soft_posterior"} and "llm_score" not in row:
            raise ValueError(f"missing llm_score for {row.get('trajectory_id')}")

    train_pool = read_jsonl(args.train_pool)
    train_records = read_jsonl(args.train_records)

    frontier_rows, frontier_summary = build_frontier_rows(
        [{**pool, "candidates": list(pool.get("candidates") or [])[:args.candidate_budget]} for pool in train_pool], trajectories, args.variant, args.temperature, args.max_paths_per_candidate
    )
    train_rows, train_summary = build_candidate_rows(
        train_pool,
        train_records,
        trajectories,
        args.variant,
        args.temperature,
        args.candidate_budget,
        args.max_train_candidates,
    )
    if args.reuse_eval_dir:
        reused_summary = json.loads(
            (args.reuse_eval_dir / "webqsp_v2_dataset_summary.json").read_text(encoding="utf-8")
        )
        dev_rows = test_rows = None
        dev_summary = reused_summary["dev"]
        test_summary = reused_summary["test"]
    else:
        dev_pool = read_jsonl(args.dev_pool)
        test_pool = read_jsonl(args.test_pool)
        dev_records = read_jsonl(args.dev_records)
        test_records = read_jsonl(args.test_records)
        dev_rows, dev_summary = build_candidate_rows(
            dev_pool, dev_records, None, args.variant, args.temperature, args.candidate_budget
        )
        test_rows, test_summary = build_candidate_rows(
            test_pool, test_records, None, args.variant, args.temperature, args.candidate_budget
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "train_frontier_rows.jsonl", frontier_rows)
    write_jsonl(args.output_dir / "dev_frontier_rows.jsonl", [])
    write_jsonl(args.output_dir / "train_candidate_rows.jsonl", train_rows)
    if args.reuse_eval_dir:
        for filename in ("dev_candidate_rows.jsonl", "test_candidate_rows.jsonl"):
            os.link(args.reuse_eval_dir / filename, args.output_dir / filename)
    else:
        write_jsonl(args.output_dir / "dev_candidate_rows.jsonl", dev_rows or [])
        write_jsonl(args.output_dir / "test_candidate_rows.jsonl", test_rows or [])
    write_json(
        args.output_dir / "webqsp_v2_dataset_summary.json",
        {
            "dataset": "WebQSP",
            "variant": args.variant,
            "temperature": args.temperature,
            "candidate_budget": args.candidate_budget,
            "max_paths_per_candidate": args.max_paths_per_candidate,
            "max_train_candidates": args.max_train_candidates,
            "frontier": frontier_summary,
            "train": train_summary,
            "dev": dev_summary,
            "test": test_summary,
            "scored_trajectory_rows": len(trajectories),
            "scored_trajectory_qids": len({str(row["qid"]) for row in trajectories}),
            "trajectory_canonicalization": canonicalization,
            "trajectory_posterior_normalization": relation_chain_class_audit(trajectories),
            "protocol": {
                "shared_deployment_pool_for_train_and_inference": True,
                "gold_used_only_for_training_targets_and_evaluation": True,
                "teacher_scores_used_at_inference": False,
                "reused_eval_rows_from": str(args.reuse_eval_dir) if args.reuse_eval_dir else None,
            },
        },
    )


if __name__ == "__main__":
    main()
