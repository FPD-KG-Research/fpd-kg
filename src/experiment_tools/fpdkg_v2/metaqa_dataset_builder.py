from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from .canonicalize import canonicalize_trajectories
from .metaqa_backend import (
    MetaQABoundedActionGenerator,
    MetaQAGraph,
    MetaQAExample,
    mine_successful_trajectories,
    read_examples,
)
from .metaqa_candidates import CandidateEvidence, build_candidate_pool
from .posterior import PosteriorVariant, build_trajectory_posteriors
from .projector import ProjectionResult, project_trajectory_posteriors
from .schema import Action, Trajectory, VisibleState


def spread_sample(rows: list[Any], limit: int) -> list[Any]:
    if limit <= 0 or limit >= len(rows):
        return rows
    if limit == 1:
        return [rows[0]]
    indices = [round(index * (len(rows) - 1) / (limit - 1)) for index in range(limit)]
    return [rows[index] for index in indices]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_llm_scores(path: Path | None) -> dict[str, float]:
    if path is None:
        return {}
    scores: dict[str, float] = {}
    for row in (json.loads(line) for line in path.open(encoding="utf-8") if line.strip()):
        if bool(row.get("fallback_to_heuristic")):
            continue
        trajectory_id = str(row.get("trajectory_id") or "")
        value = row.get("llm_semantic_score", row.get("llm_score"))
        if not trajectory_id or value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"LLM score must be a numeric scalar for {trajectory_id}")
        score = float(value)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"LLM score outside [0, 1] for {trajectory_id}: {score}")
        if trajectory_id in scores and scores[trajectory_id] != score:
            raise ValueError(f"Conflicting cached scores for {trajectory_id}")
        scores[trajectory_id] = score
    return scores


def trajectory_score_record(trajectory: Trajectory, split: str) -> dict[str, Any]:
    edge_steps = [
        step
        for step in trajectory.steps
        if step.selected_action_id != "__STOP__"
    ]
    relations = []
    for step in edge_steps:
        selected = next(
            action
            for action in step.state.available_actions
            if action.action_id == step.selected_action_id
        )
        relations.append(selected.relation_id)
    # The scorer sees executable relation evidence but no terminal answer name.
    path_text = (
        f"hop={len(relations)}; relations={' / '.join(relations)}; "
        f"canonical_query={trajectory.scoring_unit_id}; "
        "executable=true; terminal_endpoint=[MASKED]"
    )
    return {
        "dataset": "MetaQA",
        "split": split,
        "qid": trajectory.qid,
        "question": trajectory.question,
        "trajectory_id": trajectory.trajectory_id,
        "canonical_unit": trajectory.scoring_unit_id,
        "successful": trajectory.successful,
        "path_text": path_text,
        "heuristic_alignment_score": float(trajectory.heuristic_score or 0.0),
        "hop_length": len(relations),
        "relations": relations,
        "executable": True,
    }


def action_text(action: Action) -> str:
    if action.kind == "stop":
        return "action: STOP"
    return (
        f"action source: {action.source_id}; relation: {action.relation_id}; "
        f"target: {action.target_id}"
    )


def state_text(state: VisibleState) -> str:
    if not state.path_actions:
        path = "root"
    else:
        path = " -> ".join(
            f"{action.source_id} [{action.relation_id}] {action.target_id}"
            for action in state.path_actions
        )
    return (
        f"depth: {state.depth}; frontier: {'; '.join(state.frontier_entity_ids)}; "
        f"path: {path}"
    )


def build_frontier_rows(
    trajectories: list[Trajectory],
    projections: ProjectionResult,
    source_hop_by_qid: dict[str, int],
) -> list[dict[str, Any]]:
    state_lookup: dict[str, VisibleState] = {}
    question_by_qid: dict[str, str] = {}
    for trajectory in trajectories:
        question_by_qid[trajectory.qid] = trajectory.question
        for step in trajectory.steps:
            previous = state_lookup.setdefault(step.state.state_id, step.state)
            if previous != step.state:
                raise ValueError(f"Inconsistent visible state payload: {step.state.state_id}")

    rows: list[dict[str, Any]] = []
    for qid, question_projection in projections.questions.items():
        for state_projection in question_projection.states:
            state = state_lookup[state_projection.state_id]
            for action in state.available_actions:
                rows.append(
                    {
                        "qid": qid,
                        "question": question_by_qid[qid],
                        "state_id": state.state_id,
                        "state_mass": state_projection.state_mass,
                        "state_text": state_text(state),
                        "action_id": action.action_id,
                        "action_text": action_text(action),
                        "target": state_projection.action_posterior[action.action_id],
                        "source_hop_diagnostic": source_hop_by_qid[qid],
                    }
                )
    return rows


def build_candidate_rows(
    examples: list[MetaQAExample],
    pools: dict[str, list[CandidateEvidence]],
    projections: ProjectionResult,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for example in examples:
        candidates = pools[example.qid]
        visible_gold = set(example.gold_answer_ids) & {
            candidate.candidate_id for candidate in candidates
        }
        answer_mass = 1.0 / len(visible_gold) if visible_gold else 0.0
        projection = projections.questions.get(example.qid)
        posterior = projection.projected_candidate_posterior if projection else {}
        kappa = projection.candidate_pool_mass if projection else 0.0
        for rank, candidate in enumerate(candidates, start=1):
            rows.append(
                {
                    "qid": example.qid,
                    "question": example.question,
                    "candidate_id": candidate.candidate_id,
                    "candidate_text": candidate.evidence_text,
                    "generator_rank": rank,
                    "generator_score": candidate.generator_score,
                    "posterior_target": posterior.get(candidate.candidate_id, 0.0),
                    "posterior_coverage": kappa,
                    "answer_target": answer_mass if candidate.candidate_id in visible_gold else 0.0,
                    "is_gold_answer": candidate.candidate_id in set(example.gold_answer_ids),
                    "source_hop_diagnostic": example.source_hop,
                }
            )
    return rows


def build_split(
    examples: list[MetaQAExample],
    generator: MetaQABoundedActionGenerator,
    *,
    posterior_variant: PosteriorVariant,
    temperature: float,
    max_depth: int,
    max_trajectories: int,
    max_expanded_states: int,
    beam_width: int,
    candidate_budget: int,
    llm_scores: dict[str, float] | None = None,
    trajectory_export_path: Path | None = None,
    split_name: str = "train",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    raw_trajectories: list[Trajectory] = []
    mining_audits = []
    pools: dict[str, list[CandidateEvidence]] = {}
    deployment_supports: dict[str, dict[str, set[str]]] = {}
    pool_audits = []
    gold_by_qid = {}
    source_hop_by_qid = {}

    for example in examples:
        trajectories, mining_audit = mine_successful_trajectories(
            example,
            generator,
            max_depth=max_depth,
            max_trajectories=max_trajectories,
            max_expanded_states=max_expanded_states,
        )
        deployment_supports[example.qid] = {}
        candidates, pool_audit = build_candidate_pool(
            example,
            generator,
            max_depth=max_depth,
            beam_width=beam_width,
            candidate_budget=candidate_budget,
            deployment_actions_by_state=deployment_supports[example.qid],
        )
        raw_trajectories.extend(trajectories)
        mining_audits.append(mining_audit)
        pools[example.qid] = candidates
        pool_audits.append(pool_audit)
        gold_by_qid[example.qid] = set(example.gold_answer_ids)
        source_hop_by_qid[example.qid] = example.source_hop

    canonical, canonical_audit = canonicalize_trajectories(raw_trajectories)
    if trajectory_export_path is not None:
        write_jsonl(
            trajectory_export_path,
            [trajectory_score_record(trajectory, split_name) for trajectory in canonical],
        )
    posterior_trajectories = canonical
    missing_llm_trajectory_ids: list[str] = []
    if posterior_variant in {
        PosteriorVariant.HARD_TOP1_LLM,
        PosteriorVariant.LLM_SOFT,
    }:
        score_map = llm_scores or {}
        # A validated canonical unit supplies one score to all of its grounded
        # realizations, even if a compact cache contains only one representative.
        unit_scores: dict[tuple[str, str], float] = {}
        for trajectory in canonical:
            if trajectory.trajectory_id not in score_map:
                continue
            key = (trajectory.qid, trajectory.scoring_unit_id)
            value = score_map[trajectory.trajectory_id]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Accepted LLM scores must be finite numeric scalars in [0, 1]")
            if key in unit_scores and unit_scores[key] != value:
                raise ValueError("Conflicting scores for the same MetaQA canonical scoring unit")
            unit_scores[key] = float(value)
        missing_llm_trajectory_ids = [
            t.trajectory_id for t in canonical if (t.qid, t.scoring_unit_id) not in unit_scores
        ]
        posterior_trajectories = [
            replace(t, llm_score=unit_scores[(t.qid, t.scoring_unit_id)])
            for t in canonical if (t.qid, t.scoring_unit_id) in unit_scores
        ]
    posterior = build_trajectory_posteriors(
        posterior_trajectories,
        posterior_variant,
        temperature=temperature,
    )
    candidate_pool_by_qid = {
        qid: {candidate.candidate_id for candidate in candidates}
        for qid, candidates in pools.items()
    }
    projections = project_trajectory_posteriors(
        posterior_trajectories,
        posterior,
        gold_by_qid,
        candidate_pool_by_qid,
        deployment_actions_by_qid=deployment_supports,
    )
    frontier_rows = build_frontier_rows(posterior_trajectories, projections, source_hop_by_qid)
    candidate_rows = build_candidate_rows(examples, pools, projections)

    visible_qids = {
        row["qid"] for row in candidate_rows if row["is_gold_answer"]
    }
    successful_qids = set(projections.questions)
    by_hop = {}
    for hop in (1, 2, 3):
        qids = {example.qid for example in examples if example.source_hop == hop}
        by_hop[str(hop)] = {
            "questions": len(qids),
            "candidate_visibility": len(qids & visible_qids) / max(1, len(qids)),
            "successful_trajectory_visibility": len(qids & successful_qids) / max(1, len(qids)),
        }
    summary = {
        "questions": len(examples),
        "candidate_visibility": len(visible_qids) / max(1, len(examples)),
        "successful_trajectory_visibility": len(successful_qids) / max(1, len(examples)),
        "raw_trajectories": len(raw_trajectories),
        "canonicalization": canonical_audit.to_dict(),
        "posterior_trajectory_count": len(posterior_trajectories),
        "excluded_unscored_llm_trajectories": len(missing_llm_trajectory_ids),
        "excluded_unscored_llm_qids": len(
            {
                trajectory.qid
                for trajectory in canonical
                if trajectory.trajectory_id in set(missing_llm_trajectory_ids)
            }
        ),
        "avg_frontier_retained_mass": sum(p.frontier_retained_mass for p in projections.questions.values()) / max(1, len(projections.questions)),
        "frontier_rows": len(frontier_rows),
        "frontier_states": len({row["state_id"] for row in frontier_rows}),
        "candidate_rows": len(candidate_rows),
        "avg_candidates": len(candidate_rows) / max(1, len(examples)),
        "avg_posterior_coverage": sum(
            projection.candidate_pool_mass for projection in projections.questions.values()
        ) / max(1, len(projections.questions)),
        "mining_truncations": sum(row.truncated_by_state_budget for row in mining_audits),
        "beam_truncations": sum(row.truncated_by_beam for row in pool_audits),
        "by_hop_diagnostic": by_hop,
    }
    return frontier_rows, candidate_rows, summary


def load_combined_examples(
    roots: dict[int, Path],
    *,
    split: str,
    limit_per_hop: int,
) -> list[MetaQAExample]:
    examples: list[MetaQAExample] = []
    for hop in (1, 2, 3):
        path = roots[hop] / f"{hop}-hop" / "vanilla" / f"qa_{split}.txt"
        examples.extend(
            spread_sample(
                read_examples(path, split=split, source_hop=hop),
                limit_per_hop,
            )
        )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-1hop", required=True, type=Path)
    parser.add_argument("--root-2hop", required=True, type=Path)
    parser.add_argument("--root-3hop", required=True, type=Path)
    parser.add_argument("--kb", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--train-limit-per-hop", type=int, default=100)
    parser.add_argument("--dev-limit-per-hop", type=int, default=50)
    parser.add_argument("--edge-budget", type=int, default=16)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--max-trajectories", type=int, default=32)
    parser.add_argument("--max-expanded-states", type=int, default=10000)
    parser.add_argument("--beam-width", type=int, default=64)
    parser.add_argument("--candidate-budget", type=int, default=128)
    parser.add_argument(
        "--posterior-variant",
        choices=[
            PosteriorVariant.HARD_TOP1_LLM.value,
            PosteriorVariant.UNIFORM_SUCCESSFUL.value,
            PosteriorVariant.HEURISTIC.value,
            PosteriorVariant.LLM_SOFT.value,
        ],
        default=PosteriorVariant.LLM_SOFT.value,
    )
    parser.add_argument(
        "--dev-posterior-variant",
        choices=[variant.value for variant in PosteriorVariant],
        default=PosteriorVariant.HEURISTIC.value,
    )
    parser.add_argument("--train-llm-score-jsonl", type=Path)
    parser.add_argument("--dev-llm-score-jsonl", type=Path)
    parser.add_argument("--export-trajectories", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.1)
    args = parser.parse_args()

    if args.posterior_variant in {PosteriorVariant.LLM_SOFT.value, PosteriorVariant.HARD_TOP1_LLM.value} and not args.train_llm_score_jsonl:
        parser.error("LLM supervision requires --train-llm-score-jsonl. For score export use --posterior-variant uniform_successful_trajectories --export-trajectories.")

    roots = {1: args.root_1hop, 2: args.root_2hop, 3: args.root_3hop}
    graph = MetaQAGraph(args.kb)
    generator = MetaQABoundedActionGenerator(
        graph,
        edge_budget=args.edge_budget,
        bidirectional=True,
    )
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    train_llm_scores = load_llm_scores(args.train_llm_score_jsonl)
    dev_llm_scores = load_llm_scores(args.dev_llm_score_jsonl)
    split_summaries = {}
    for split, limit in (
        ("train", args.train_limit_per_hop),
        ("dev", args.dev_limit_per_hop),
    ):
        examples = load_combined_examples(
            roots,
            split=split,
            limit_per_hop=limit,
        )
        split_variant = (
            PosteriorVariant(args.posterior_variant)
            if split == "train"
            else PosteriorVariant(args.dev_posterior_variant)
        )
        frontier_rows, candidate_rows, summary = build_split(
            examples,
            generator,
            posterior_variant=split_variant,
            temperature=args.temperature,
            max_depth=args.max_depth,
            max_trajectories=args.max_trajectories,
            max_expanded_states=args.max_expanded_states,
            beam_width=args.beam_width,
            candidate_budget=args.candidate_budget,
            llm_scores=train_llm_scores if split == "train" else dev_llm_scores,
            trajectory_export_path=(
                out / f"{split}_successful_trajectories_for_scoring.jsonl"
                if args.export_trajectories
                else None
            ),
            split_name=split,
        )
        write_jsonl(out / f"{split}_frontier_rows.jsonl", frontier_rows)
        write_jsonl(out / f"{split}_candidate_rows.jsonl", candidate_rows)
        summary["posterior_variant"] = split_variant.value
        split_summaries[split] = summary

    final = {
        "verdict": "FPDKG_V2_METAQA_UNIFIED_DATASET_COMPLETE",
        "posterior_variant": args.posterior_variant,
        "dev_posterior_variant": args.dev_posterior_variant,
        "train_llm_score_jsonl": args.train_llm_score_jsonl.name if args.train_llm_score_jsonl else None,
        "dev_llm_score_jsonl": args.dev_llm_score_jsonl.name if args.dev_llm_score_jsonl else None,
        "temperature": args.temperature,
        "config": {
            "edge_budget": args.edge_budget,
            "max_depth": args.max_depth,
            "max_trajectories": args.max_trajectories,
            "max_expanded_states": args.max_expanded_states,
            "beam_width": args.beam_width,
            "candidate_budget": args.candidate_budget,
            "hop_label_as_model_feature": False,
            "adapter": "fixed_pool_auxiliary_frontier",
        },
        "graph": {
            "triples": graph.triple_count,
            "entities": graph.entity_count,
            "relations": graph.relation_count,
        },
        "splits": split_summaries,
    }
    (out / "metaqa_unified_dataset_summary.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
