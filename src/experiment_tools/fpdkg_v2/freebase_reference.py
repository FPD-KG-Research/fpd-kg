"""Bounded executable program adapter over a local Freebase triple snapshot.

This self-contained adapter operates on a local KG snapshot. No labels or
teacher outputs enter enumeration.
See docs/FREEBASE_REFERENCE.md for the input contract and supported grammar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


Program = tuple


def serialize(program: Program) -> str:
    return json.dumps(program, ensure_ascii=False, separators=(",", ":"))


def program_id(program: Program) -> str:
    return hashlib.sha256(serialize(program).encode()).hexdigest()[:24]


def finite_score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and 0 <= value <= 1 else None


@dataclass(frozen=True)
class Budget:
    max_depth: int = 3
    beam_size: int = 32
    max_candidates: int = 128
    max_relations: int = 24
    allow_count: bool = True
    allow_extrema: bool = True
    allow_intersection: bool = True

    def __post_init__(self):
        if min(self.max_depth, self.beam_size, self.max_candidates, self.max_relations) < 1:
            raise ValueError("All search budgets must be positive")


class TripleGraph:
    """An in-memory KG. Nodes, literal lexemes, and relation IDs remain exact."""
    def __init__(self, triples: list[tuple[str, str, str]]):
        self.forward = defaultdict(lambda: defaultdict(set))
        self.reverse = defaultdict(lambda: defaultdict(set))
        for subject, relation, obj in sorted(set(triples)):
            self.forward[subject][relation].add(obj)
            self.reverse[obj][relation].add(subject)

    def neighbors(self, node: str, relation: str, direction: str) -> set[str]:
        if direction not in {"out", "in"}:
            raise ValueError("Direction must be out or in")
        index = self.forward if direction == "out" else self.reverse
        return set(index.get(node, {}).get(relation, set()))

    def relations(self, nodes: set[str]) -> list[tuple[str, str]]:
        return sorted({(direction, rel) for node in nodes
                       for direction, index in (("out", self.forward), ("in", self.reverse))
                       for rel in index.get(node, {})})

    def execute(self, program: Program) -> set[str]:
        op = program[0]
        if op == "ENTITY":
            return {program[1]}
        if op == "JOIN":
            _, direction, relation, child = program
            return {target for node in self.execute(child)
                    for target in self.neighbors(node, relation, direction)}
        if op == "AND":
            return self.execute(program[1]) & self.execute(program[2])
        if op == "COUNT":
            return {str(len(self.execute(program[1])))}
        if op in {"ARGMAX", "ARGMIN", "LT", "LE", "GT", "GE"}:
            _, direction, relation, child, *threshold = program
            values = {}
            for node in self.execute(child):
                numeric = []
                for literal in self.neighbors(node, relation, direction):
                    try:
                        value = float(literal)
                    except ValueError:
                        continue
                    if math.isfinite(value):
                        numeric.append(value)
                if numeric:
                    values[node] = max(numeric) if op == "ARGMAX" else min(numeric)
            if not values:
                return set()
            if op in {"ARGMAX", "ARGMIN"}:
                best = (max if op == "ARGMAX" else min)(values.values())
                return {node for node, value in values.items() if value == best}
            threshold_value = float(threshold[0])
            comparisons = {"LT": lambda a: a < threshold_value,
                           "LE": lambda a: a <= threshold_value,
                           "GT": lambda a: a > threshold_value,
                           "GE": lambda a: a >= threshold_value}
            # Existential comparison over all relation values, preserving bindings.
            return {node for node in self.execute(child)
                    if any(_numeric_matches(x, comparisons[op])
                           for x in self.neighbors(node, relation, direction))}
        raise ValueError(f"Unsupported operator: {op}")


def _numeric_matches(value, compare):
    try:
        number = float(value)
    except ValueError:
        return False
    return math.isfinite(number) and compare(number)


def preference(question: str, program: Program) -> tuple:
    words = set(question.lower().split())
    tokens = set(serialize(program).lower().replace(".", " ").replace("_", " ").split())
    return (-len(words & tokens), len(serialize(program)), serialize(program))


def enumerate_programs(graph: TripleGraph, question: str, topics: list[str],
                       literals: list[str], budget: Budget) -> dict[str, Any]:
    """Generate candidate programs and their exact decision paths without labels.

    A state is one exact program prefix. Its actions are grammar extensions.
    Frontier supervision is auxiliary; lexical bounded enumeration is reused
    unchanged at inference, then the student's candidate head ranks its pool.
    """
    roots = [("ENTITY", value) for value in sorted(set(topics))]
    traces = {serialize(root): (("ROOT", serialize(root)),) for root in roots}
    available = {"ROOT": [serialize(root) for root in roots]}
    programs = {serialize(root): root for root in roots}
    terminal = {}
    frontier = roots[:budget.beam_size]
    numeric_literals = []
    for literal in sorted(set(literals)):
        try:
            if math.isfinite(float(literal)):
                numeric_literals.append(literal)
        except ValueError:
            pass
    # Only predictions/mention-linked entities and literals may be supplied.
    for _depth in range(budget.max_depth):
        next_programs = {}
        for parent in frontier:
            state = serialize(parent)
            denotation = graph.execute(parent)
            extensions = []
            rels = graph.relations(denotation)[:budget.max_relations]
            for direction, relation in rels:
                extensions.append(("JOIN", direction, relation, parent))
                if budget.allow_extrema:
                    extensions.extend((op, direction, relation, parent) for op in ("ARGMAX", "ARGMIN"))
                for value in numeric_literals:
                    extensions.extend((op, direction, relation, parent, value) for op in ("LT", "LE", "GT", "GE"))
            if budget.allow_count:
                extensions.append(("COUNT", parent))
            if budget.allow_intersection:
                # Partners come from the same question/KG-only frontier.
                extensions.extend(("AND", parent, partner) for partner in frontier if partner != parent)
            extensions = sorted(set(extensions), key=lambda p: preference(question, p))
            available[state] = [serialize(p) for p in extensions]
            for program in extensions:
                key = serialize(program)
                outputs = graph.execute(program)
                if not outputs:
                    continue
                programs[key] = program
                # Exact construction order is retained, including AND binding.
                traces.setdefault(key, traces[state] + ((state, key),))
                terminal[key] = sorted(outputs)
                if program[0] != "COUNT":
                    next_programs[key] = program
        frontier = sorted(next_programs.values(), key=lambda p: preference(question, p))[:budget.beam_size]
        if not frontier:
            break
    selected = sorted(terminal, key=lambda k: preference(question, programs[k]))[:budget.max_candidates]
    return {"question": question, "candidates": [
                {"candidate_id": program_id(programs[key]), "program": key,
                 "candidate_text": key, "denotation": terminal[key],
                 "decisions": list(traces[key])} for key in selected],
            "states": available}


def make_rows(qid: str, pool: dict[str, Any], gold: set[str],
              scores: dict[str, float], temperature: float = 0.25,
              variant: str = "llm_soft_posterior") -> tuple[list[dict], list[dict], list[dict]]:
    """Equations (1)-(7), applied after the inference-time pool is frozen.

    A complete program is one canonical unit and terminal candidate. Distinct
    programs with equal denotations remain distinct; exact duplicates were
    removed by enumeration. Identity terminal attribution gives kappa=1 for
    validated successful programs within this bounded reference pool.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    candidates = pool["candidates"]
    positives = [i for i, c in enumerate(candidates) if set(c["denotation"]) & gold]
    requests = [{"qid": qid, "unit_id": c["candidate_id"], "question": pool["question"],
                 "program": c["program"]} for i, c in enumerate(candidates) if i in positives]
    if variant == "answer_only":
        supported = []
    elif variant in {"uniform_successful_trajectories", "heuristic_posterior"}:
        supported = positives
    elif variant in {"llm_soft_posterior", "hard_top1_llm"}:
        supported = [i for i in positives if finite_score(scores.get(candidates[i]["candidate_id"])) is not None]
    else:
        raise ValueError("Unsupported posterior variant")
    mass = {}
    if supported:
        if variant == "hard_top1_llm":
            best = max(supported, key=lambda i: (scores[candidates[i]["candidate_id"]], -i))
            mass = {i: float(i == best) for i in supported}
        else:
            if variant == "heuristic_posterior":
                question_tokens = set(re.findall(r"[a-z0-9]+", pool["question"].lower()))
                program_tokens = [set(re.findall(r"[a-z0-9]+", candidates[i]["program"].lower())) for i in supported]
                values = [len(question_tokens & tokens) / max(1, len(question_tokens | tokens)) for tokens in program_tokens]
            else:
                values = [0.0 if variant == "uniform_successful_trajectories" else scores[candidates[i]["candidate_id"]] for i in supported]
            weights = [math.exp((value-max(values))/temperature) for value in values]
            mass = {i: w/sum(weights) for i, w in zip(supported, weights)}
    joint = defaultdict(lambda: defaultdict(float))
    for index, probability in mass.items():
        decisions = candidates[index]["decisions"]
        for state, action in decisions:
            joint[state][action] += probability / len(decisions)
    frontier_rows = []
    for state, actions in sorted(joint.items()):
        state_mass = sum(actions.values())
        if state_mass <= 0:
            continue
        for action in pool["states"][state]:
            frontier_rows.append({"qid": qid, "state_id": qid + "::" + hashlib.sha256(state.encode()).hexdigest(),
                                  "question": pool["question"], "state_text": state,
                                  "action_text": action, "target": actions.get(action, 0.0)/state_mass,
                                  "state_mass": state_mass, "state_depth": 0})
    candidate_rows = [{"qid": qid, "question": pool["question"],
                       "candidate_id": c["candidate_id"], "candidate_text": c["candidate_text"],
                       "denotation": c["denotation"], "posterior_target": mass.get(i, 0.0),
                       "posterior_coverage": float(bool(supported)),
                       "answer_target": 1/len(positives) if i in positives else 0.0,
                       "is_gold_answer": i in positives, "candidate_rank": i + 1,
                       "source_hop_diagnostic": 0} for i, c in enumerate(candidates)]
    return frontier_rows, candidate_rows, requests


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triples", type=Path, required=True, help="JSONL with subject, relation, object")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--scores", type=Path, help="JSONL qid, unit_id, score; omitted means no LLM targets")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--beam-size", type=int, default=32)
    parser.add_argument("--max-candidates", type=int, default=128)
    parser.add_argument("--max-relations", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--variant", default="llm_soft_posterior", choices=["llm_soft_posterior", "hard_top1_llm", "uniform_successful_trajectories", "heuristic_posterior", "answer_only"])
    args = parser.parse_args()
    graph = TripleGraph([(str(r["subject"]), str(r["relation"]), str(r["object"])) for r in read_jsonl(args.triples)])
    budget = Budget(args.max_depth, args.beam_size, args.max_candidates, args.max_relations)
    scores = defaultdict(dict)
    for row in read_jsonl(args.scores) if args.scores else []:
        value = finite_score(row.get("score"))
        if value is None:
            raise ValueError("Score cache contains a malformed scalar")
        qid, unit = str(row["qid"]), str(row["unit_id"])
        if unit in scores[qid] and scores[qid][unit] != value:
            raise ValueError("Conflicting cached score for one canonical unit")
        scores[qid][unit] = value
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seen_qids = set()
    summary = {"adapter": "new_local_program_reference", "budget": vars(args).copy(), "splits": {}}
    summary["budget"] = {k: v for k, v in vars(args).items() if k in Budget.__dataclass_fields__}
    for split in ("train", "dev", "test"):
        path = getattr(args, split)
        if path is None:
            continue
        all_frontier, all_candidates, all_requests, pools = [], [], [], []
        rows = read_jsonl(path)
        for row in rows:
            qid = str(row["qid"])
            if qid in seen_qids:
                raise ValueError("Duplicate qid across or within train/dev/test")
            seen_qids.add(qid)
            pool = enumerate_programs(graph, str(row["question"]), list(row["topic_entities"]), list(row.get("linked_literals", [])), budget)
            pools.append({"qid": qid, **pool})
            frontier, candidates, requests = make_rows(qid, pool, set(map(str, row.get("answers", []))),
                                                       scores[qid] if split == "train" else {}, args.temperature,
                                                       args.variant if split == "train" else "answer_only")
            all_frontier.extend(frontier); all_candidates.extend(candidates); all_requests.extend(requests)
        write_jsonl(args.output_dir / f"{split}_frontier_rows.jsonl", all_frontier)
        write_jsonl(args.output_dir / f"{split}_candidate_rows.jsonl", all_candidates)
        write_jsonl(args.output_dir / f"{split}_pools.jsonl", pools)
        if split == "train":
            write_jsonl(args.output_dir / "score_requests.jsonl", all_requests)
        summary["splits"][split] = {"questions": len(rows), "candidate_rows": len(all_candidates), "frontier_rows": len(all_frontier)}
    (args.output_dir / "adapter_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
