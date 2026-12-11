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

from .freebase_contract import canonical_unit_key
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
    return re.sub(r"\s+", " ", str(value or "")).strip()


def tokens(value: Any) -> set[str]:
    return {token for token in re.sub(r"[^a-z0-9 ]", " ", norm_relation(value)).split() if len(token) > 1}


def lexical_overlap(question: str, relations: list[str]) -> float:
    left = tokens(question)
    right = tokens(" ".join(relations))
    return len(left & right) / max(1, len(left | right))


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
    """Normalize relation-chain classes, then split class mass across trajectories."""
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
            any(size > 1 for size in classes.values())
            for classes in classes_by_qid.values()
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
            str(row.get("candidate_code") or row.get("candidate_id") or ""),
        )
        groups[key].append(row)

    canonical: list[dict[str, Any]] = []
    score_conflicts = 0
    for duplicates in groups.values():
        record = copy.deepcopy(duplicates[0])
        values = [float(row["llm_alignment_score"]) for row in duplicates if finite_score(row.get("llm_alignment_score")) is not None]
        if values:
            if max(values) - min(values) > 1e-9:
                raise ValueError("Conflicting scores for exact duplicate trajectories")
            score_conflicts += int(max(values) - min(values) > 1e-9)
            record["llm_alignment_score"] = sum(values) / len(values)
        record.pop("posterior_weight_llm", None)
        if finite_score(record.get("llm_alignment_score")) is None:
            record["llm_alignment_score"] = None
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
        valid = [i for i, row in enumerate(rows) if finite_score(row.get("llm_alignment_score")) is not None]
        if len(valid) != len(rows):
            values = trajectory_distribution([rows[i] for i in valid], variant, temperature) if valid else []
            mass = dict(zip(valid, values))
            return [mass.get(i, 0.0) for i in range(len(rows))]
    if variant in {"uniform_successful_trajectories", "answer_only"}:
        return [1.0 / len(rows)] * len(rows)
    if variant == "hard_top1_llm":
        scores = [float(row["llm_alignment_score"]) for row in rows]
        best = max(range(len(rows)), key=lambda index: (scores[index], str(rows[index]["trajectory_id"])))
        return [1.0 if index == best else 0.0 for index in range(len(rows))]
    if variant == "heuristic_posterior":
        scores = [
            lexical_overlap(str(row.get("question") or ""), list(row.get("relations") or []))
            - 0.03 * max(0, int(row.get("path_len") or len(row.get("relations") or [])) - 1)
            for row in rows
        ]
        return class_level_softmax_allocation(rows, scores, temperature)
    if variant == "llm_soft_posterior":
        scores = [float(row["llm_alignment_score"]) for row in rows]
        return class_level_softmax_allocation(rows, scores, temperature)
    raise ValueError(variant)


def record_gold(record: dict[str, Any]) -> set[str]:
    output = {str(value) for value in record.get("answer_mids") or []}
    output.update(str(value) for value in record.get("answer_strings") or [])
    for answer in record.get("answers") or []:
        if isinstance(answer, dict):
            for key in ("answer_argument", "normalized_mid", "normalized_string", "entity_name"):
                if answer.get(key) is not None:
                    output.add(str(answer[key]))
    return output


def candidate_id(candidate: dict[str, Any]) -> str:
    return str(candidate.get("candidate_id") or candidate.get("id") or candidate.get("name") or "")


def candidate_paths(candidate: dict[str, Any], max_paths: int) -> list[tuple[str, ...]]:
    output = []
    for evidence in (candidate.get("raw_path_evidence") or [])[:max_paths]:
        chain = tuple(norm_relation(rel) for rel in evidence.get("relations") or [] if norm_relation(rel))
        if chain and chain not in output:
            output.append(chain)
    return output


def candidate_text(candidate: dict[str, Any]) -> str:
    return (
        f"candidate: {candidate.get('name') or candidate_id(candidate)}; "
        f"type: {candidate.get('type') or ''}; evidence: {candidate.get('rich_evidence') or candidate.get('evidence') or ''}"
    )


def build_frontier_rows(
    packs: list[dict[str, Any]],
    trajectories: list[dict[str, Any]],
    variant: str,
    temperature: float,
    max_paths: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    packs_by = {str(row["qid"]): row for row in packs}
    by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in trajectories:
        by_qid[str(row["qid"])].append(row)

    output = []
    unsupported_mass = 0.0
    zero_mass_states_skipped = 0
    projection_coverages: list[float] = []
    for qid, successful in sorted(by_qid.items()):
        pack = packs_by.get(qid)
        if not pack:
            projection_coverages.append(0.0)
            continue
        probabilities = trajectory_distribution(successful, variant, temperature)
        support: dict[tuple[str, ...], set[str]] = defaultdict(set)
        names: dict[tuple[tuple[str, ...], str], list[str]] = defaultdict(list)
        for candidate in pack.get("candidates") or []:
            for chain in candidate_paths(candidate, max_paths):
                for depth, action in enumerate(chain):
                    prefix = chain[:depth]
                    support[prefix].add(action)
                    values = names[(prefix, action)]
                    name = str(candidate.get("name") or "")
                    if name and name not in values and len(values) < 6:
                        values.append(name)

        joint: dict[tuple[str, ...], dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for trajectory, probability in zip(successful, probabilities):
            chain = tuple(norm_relation(rel) for rel in trajectory.get("relations") or [] if norm_relation(rel))
            if not chain:
                continue
            step_mass = probability / len(chain)
            for depth, action in enumerate(chain):
                prefix = chain[:depth]
                if action not in support.get(prefix, set()):
                    unsupported_mass += step_mass
                    continue
                joint[prefix][action] += step_mass

        total_state_mass = sum(sum(actions.values()) for actions in joint.values())
        projection_coverages.append(min(1.0, max(0.0, total_state_mass)))
        if total_state_mass <= 0:
            continue
        question = str(pack.get("question") or successful[0].get("question") or "")
        for prefix in sorted(joint):
            raw_mass = sum(joint[prefix].values())
            if raw_mass <= 0:
                zero_mass_states_skipped += 1
                continue
            state_id = qid + "||" + ("root" if not prefix else " / ".join(prefix))
            state_text = f"depth: {len(prefix)}; path: {' / '.join(prefix) if prefix else 'root'}"
            for action in sorted(support[prefix]):
                output.append(
                    {
                        "qid": qid,
                        "state_id": state_id,
                        "question": question,
                        "state_text": state_text,
                        "action_text": f"relation: {action}; reachable candidates: {'; '.join(names.get((prefix, action), []))}",
                        "target": joint[prefix].get(action, 0.0) / raw_mass,
                        "state_mass": raw_mass / total_state_mass,
                        "state_depth": len(prefix),
                    }
                )
    action_counts = [
        len(actions)
        for pack in packs
        for actions in _frontier_support_counts(pack, max_paths)
    ]
    return output, {
        "frontier_rows": len(output),
        "frontier_states": len({row["state_id"] for row in output}),
        "frontier_qids": len({row["qid"] for row in output}),
        "frontier_projection_attempted_qids": len(projection_coverages),
        "avg_frontier_projection_coverage": sum(projection_coverages) / max(1, len(projection_coverages)),
        "min_frontier_projection_coverage": min(projection_coverages, default=0.0),
        "fully_supported_frontier_qids": sum(value >= 1.0 - 1e-9 for value in projection_coverages),
        "unsupported_success_action_mass_before_projection": unsupported_mass,
        "zero_mass_states_skipped": zero_mass_states_skipped,
        "avg_deployment_actions_per_state": sum(action_counts) / max(1, len(action_counts)),
        "max_deployment_actions_per_state": max(action_counts, default=0),
        "action_level": "relation-level (candidate packs do not retain intermediate entity IDs)",
    }


def _frontier_support_counts(pack: dict[str, Any], max_paths: int) -> list[set[str]]:
    support: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for candidate in pack.get("candidates") or []:
        for chain in candidate_paths(candidate, max_paths):
            for depth, action in enumerate(chain):
                support[chain[:depth]].add(action)
    return list(support.values())


def build_candidate_rows(
    packs: list[dict[str, Any]],
    records: list[dict[str, Any]],
    trajectories: list[dict[str, Any]] | None,
    variant: str,
    temperature: float,
    max_candidates: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records_by = {str(row["qid"]): row for row in records}
    by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in trajectories or []:
        by_qid[str(row["qid"])].append(row)

    output = []
    visible = posterior_supported = 0
    for pack in packs:
        qid = str(pack["qid"])
        candidates = list(pack.get("candidates") or [])
        gold = record_gold(records_by.get(qid, {}))
        successful = by_qid.get(qid, [])
        candidate_mass: dict[str, float] = defaultdict(float)
        if successful:
            for trajectory, probability in zip(successful, trajectory_distribution(successful, variant, temperature)):
                candidate_mass[str(trajectory.get("candidate_code") or trajectory.get("candidate_id"))] += probability

        def is_positive(candidate: dict[str, Any]) -> bool:
            return (
                str(candidate.get("code")) in candidate_mass
                or candidate_id(candidate) in gold
                or str(candidate.get("name") or "") in gold
            )

        if max_candidates and len(candidates) > max_candidates:
            candidates = candidates[:max_candidates]
        code_set = {str(candidate.get("code")) for candidate in candidates}
        coverage = sum(candidate_mass.get(code, 0.0) for code in code_set)
        projected = {code: mass / coverage for code, mass in candidate_mass.items() if code in code_set} if coverage > 0 else {}
        posterior_supported += int(coverage > 0)
        visible_gold = [candidate for candidate in candidates if candidate_id(candidate) in gold or str(candidate.get("name") or "") in gold]
        visible += int(bool(visible_gold))
        visible_ids = {candidate_id(candidate) for candidate in visible_gold}
        answer_mass = 1.0 / len(visible_gold) if visible_gold else 0.0
        for rank, candidate in enumerate(candidates, start=1):
            cid = candidate_id(candidate)
            is_gold = cid in gold or str(candidate.get("name") or "") in gold
            output.append(
                {
                    "qid": qid,
                    "question": str(pack.get("question") or records_by.get(qid, {}).get("question") or ""),
                    "candidate_id": cid,
                    "candidate_code": str(candidate.get("code") or ""),
                    "candidate_text": candidate_text(candidate),
                    "posterior_target": projected.get(str(candidate.get("code")), 0.0),
                    "posterior_coverage": coverage,
                    "answer_target": answer_mass if is_gold else 0.0,
                    "is_gold_answer": is_gold,
                    "candidate_rank": rank,
                    "source_hop_diagnostic": 0,
                }
            )
    return output, {
        "questions": len(packs),
        "candidate_rows": len(output),
        "avg_candidates": len(output) / max(1, len(packs)),
        "candidate_visibility": visible / max(1, len(packs)),
        "posterior_supported_questions": posterior_supported,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-pack", type=Path, required=True)
    parser.add_argument("--dev-pack", type=Path, required=True)
    parser.add_argument("--train-records", type=Path, required=True)
    parser.add_argument("--dev-records", type=Path, required=True)
    parser.add_argument("--scored-trajectories", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--max-paths-per-candidate", type=int, default=12)
    parser.add_argument("--max-train-candidates", type=int, default=64)
    parser.add_argument("--reuse-eval-dir", type=Path)
    args = parser.parse_args()

    train_packs = read_jsonl(args.train_pack)
    train_records = read_jsonl(args.train_records)
    raw_trajectories = read_jsonl(args.scored_trajectories)
    trajectories, canonicalization = canonicalize_scored_trajectories(raw_trajectories)
    frontier_rows, frontier_summary = build_frontier_rows(
        [{**pack, "candidates": list(pack.get("candidates") or [])[:args.max_train_candidates]} for pack in train_packs], trajectories, args.variant, args.temperature, args.max_paths_per_candidate
    )
    train_rows, train_summary = build_candidate_rows(
        train_packs, train_records, trajectories, args.variant, args.temperature, args.max_train_candidates
    )
    if args.reuse_eval_dir:
        reused_summary = json.loads(
            (args.reuse_eval_dir / "grailqa_v2_dataset_summary.json").read_text(encoding="utf-8")
        )
        dev_rows = None
        dev_summary = reused_summary["dev"]
    else:
        dev_packs = read_jsonl(args.dev_pack)
        dev_records = read_jsonl(args.dev_records)
        dev_rows, dev_summary = build_candidate_rows(
            dev_packs, dev_records, None, args.variant, args.temperature, args.max_train_candidates
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "train_frontier_rows.jsonl", frontier_rows)
    write_jsonl(args.output_dir / "dev_frontier_rows.jsonl", [])
    write_jsonl(args.output_dir / "train_candidate_rows.jsonl", train_rows)
    if args.reuse_eval_dir:
        os.link(args.reuse_eval_dir / "dev_candidate_rows.jsonl", args.output_dir / "dev_candidate_rows.jsonl")
    else:
        write_jsonl(args.output_dir / "dev_candidate_rows.jsonl", dev_rows or [])
    write_json(
        args.output_dir / "grailqa_v2_dataset_summary.json",
        {
            "dataset": "GrailQA",
            "variant": args.variant,
            "temperature": args.temperature,
            "max_train_candidates": args.max_train_candidates,
            "max_paths_per_candidate": args.max_paths_per_candidate,
            "frontier": frontier_summary,
            "train": train_summary,
            "dev": dev_summary,
            "trajectory_rows": len(trajectories),
            "trajectory_qids": len({str(row["qid"]) for row in trajectories}),
            "trajectory_canonicalization": canonicalization,
            "trajectory_posterior_normalization": (
                relation_chain_class_audit(trajectories)
                if args.variant in {"llm_soft_posterior", "heuristic_posterior"}
                else {"normalization_unit": "trajectory_row"}
            ),
            "paper_scope": "entity-ranking diagnostic on frozen dev500; not official logical-form EM/F1",
            "reused_eval_rows_from": str(args.reuse_eval_dir) if args.reuse_eval_dir else None,
        },
    )


if __name__ == "__main__":
    main()
