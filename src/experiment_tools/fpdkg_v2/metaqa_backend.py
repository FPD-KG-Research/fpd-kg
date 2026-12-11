from __future__ import annotations

import re
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .schema import Action, Trajectory, TrajectoryStep, VisibleState


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).replace("_", " ").lower()).strip()


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", normalize(text)))


@dataclass(frozen=True, slots=True)
class MetaQAExample:
    qid: str
    split: str
    question: str
    topic_entity_ids: tuple[str, ...]
    gold_answer_ids: tuple[str, ...]
    source_hop: int
    source_line_index: int


def parse_qa_line(line: str, *, split: str, source_hop: int, line_index: int) -> MetaQAExample:
    try:
        raw_question, raw_answers = line.rstrip("\n").split("\t", 1)
    except ValueError as exc:
        raise ValueError(f"Malformed MetaQA line {source_hop}hop/{split}/{line_index}") from exc
    topics = tuple(re.findall(r"\[([^\]]+)\]", raw_question))
    if not topics:
        raise ValueError(f"MetaQA question has no bracketed topic entity: {raw_question}")
    question = re.sub(r"\[([^\]]+)\]", r"\1", raw_question)
    answers = tuple(answer for answer in raw_answers.split("|") if answer)
    if not answers:
        raise ValueError(f"MetaQA question has no answers: {raw_question}")
    return MetaQAExample(
        qid=f"metaqa::{source_hop}hop::{split}::{line_index}",
        split=split,
        question=question,
        topic_entity_ids=topics,
        gold_answer_ids=answers,
        source_hop=source_hop,
        source_line_index=line_index,
    )


def read_examples(path: Path, *, split: str, source_hop: int) -> list[MetaQAExample]:
    rows: list[MetaQAExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            if line.rstrip("\n"):
                rows.append(
                    parse_qa_line(
                        line,
                        split=split,
                        source_hop=source_hop,
                        line_index=line_index,
                    )
                )
    return rows


class MetaQAGraph:
    REVERSE_PREFIX = "rev::"

    def __init__(self, kb_path: Path) -> None:
        triples: set[tuple[str, str, str]] = set()
        with kb_path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                line = raw.rstrip("\n")
                if not line:
                    continue
                head, relation, tail = line.split("|")
                triples.add((head, relation, tail))
        self.outgoing: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.incoming: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for head, relation, tail in sorted(triples):
            self.outgoing[head].append((relation, tail))
            self.incoming[tail].append((relation, head))
        self.triple_count = len(triples)
        self.entity_count = len(set(self.outgoing) | set(self.incoming))
        self.relation_count = len({relation for _, relation, _ in triples})

    def edge_actions(self, entity_id: str, *, bidirectional: bool) -> list[Action]:
        actions = [
            Action.edge(entity_id, relation, target)
            for relation, target in self.outgoing.get(entity_id, ())
        ]
        if bidirectional:
            actions.extend(
                Action.edge(entity_id, self.REVERSE_PREFIX + relation, source)
                for relation, source in self.incoming.get(entity_id, ())
            )
        return actions

    def neighbor_entity_ids(self, entity_id: str, *, bidirectional: bool) -> set[str]:
        neighbors = {target for _, target in self.outgoing.get(entity_id, ())}
        if bidirectional:
            neighbors.update(source for _, source in self.incoming.get(entity_id, ()))
        return neighbors

    def distance_to_targets(
        self,
        target_entity_ids: set[str],
        *,
        max_depth: int,
        bidirectional: bool,
    ) -> dict[str, int]:
        distances = {target: 0 for target in target_entity_ids}
        frontier = set(target_entity_ids)
        for depth in range(1, max_depth + 1):
            next_frontier: set[str] = set()
            for entity_id in frontier:
                # Traverse predecessors when estimating forward distance to gold.
                # With bidirectional traversal either orientation is available.
                neighbors = {source for _, source in self.incoming.get(entity_id, ())}
                if bidirectional:
                    neighbors.update(target for _, target in self.outgoing.get(entity_id, ()))
                for neighbor in neighbors:
                    if neighbor not in distances:
                        distances[neighbor] = depth
                        next_frontier.add(neighbor)
            frontier = next_frontier
            if not frontier:
                break
        return distances


@dataclass(frozen=True, slots=True)
class BoundedActionSet:
    actions: tuple[Action, ...]
    full_edge_count: int
    retained_edge_count: int


class MetaQABoundedActionGenerator:
    def __init__(
        self,
        graph: MetaQAGraph,
        *,
        edge_budget: int,
        bidirectional: bool = True,
    ) -> None:
        if edge_budget <= 0:
            raise ValueError("edge_budget must be positive")
        self.graph = graph
        self.edge_budget = edge_budget
        self.bidirectional = bidirectional

    @staticmethod
    def deployment_score(question: str, action: Action) -> tuple[float, float, str]:
        question_tokens = tokens(question)
        relation_tokens = tokens(action.relation_id.replace("rev::", ""))
        target_tokens = tokens(action.target_id)
        relation_overlap = len(question_tokens & relation_tokens) / max(1, len(relation_tokens))
        target_overlap = len(question_tokens & target_tokens) / max(1, len(target_tokens))
        return relation_overlap, 0.1 * target_overlap, action.action_id

    def generate(
        self,
        *,
        question: str,
        frontier_entity_ids: Iterable[str],
        visited_entity_ids: set[str],
    ) -> BoundedActionSet:
        edge_actions: dict[str, Action] = {}
        for entity_id in sorted(set(frontier_entity_ids)):
            for action in self.graph.edge_actions(entity_id, bidirectional=self.bidirectional):
                if action.target_id in visited_entity_ids:
                    continue
                edge_actions[action.action_id] = action
        scored = [
            (self.deployment_score(question, action), action)
            for action in edge_actions.values()
        ]
        ranked = [
            action
            for _, action in sorted(
                scored,
                key=lambda item: (-item[0][0], -item[0][1], item[0][2]),
            )
        ]
        retained = ranked[: self.edge_budget]
        return BoundedActionSet(
            actions=tuple(retained + [Action.stop()]),
            full_edge_count=len(ranked),
            retained_edge_count=len(retained),
        )


@dataclass(frozen=True, slots=True)
class MiningAudit:
    qid: str
    expanded_states: int
    full_edge_actions: int
    retained_edge_actions: int
    successful_trajectories: int
    truncated_by_state_budget: bool


def _heuristic_score(question: str, actions: tuple[Action, ...]) -> float:
    question_tokens = tokens(question)
    relation_tokens: set[str] = set()
    for action in actions:
        relation_tokens.update(tokens(action.relation_id.replace("rev::", "")))
    return len(question_tokens & relation_tokens) / max(1, len(relation_tokens))


def mine_successful_trajectories(
    example: MetaQAExample,
    generator: MetaQABoundedActionGenerator,
    *,
    max_depth: int,
    max_trajectories: int,
    max_expanded_states: int,
) -> tuple[list[Trajectory], MiningAudit]:
    if max_depth <= 0 or max_trajectories <= 0 or max_expanded_states <= 0:
        raise ValueError("Mining limits must be positive")
    gold = set(example.gold_answer_ids)
    distance_to_gold = generator.graph.distance_to_targets(
        gold,
        max_depth=max_depth,
        bidirectional=generator.bidirectional,
    )
    results: list[Trajectory] = []
    expanded_states = 0
    full_edge_actions = 0
    retained_edge_actions = 0
    truncated = False

    def search(
        current_entity: str,
        path_actions: tuple[Action, ...],
        path_steps: tuple[TrajectoryStep, ...],
        visited: frozenset[str],
    ) -> None:
        nonlocal expanded_states, full_edge_actions, retained_edge_actions, truncated
        if len(results) >= max_trajectories:
            return
        if expanded_states >= max_expanded_states:
            truncated = True
            return
        action_set = generator.generate(
            question=example.question,
            frontier_entity_ids=(current_entity,),
            visited_entity_ids=set(visited),
        )
        expanded_states += 1
        full_edge_actions += action_set.full_edge_count
        retained_edge_actions += action_set.retained_edge_count
        state = VisibleState(
            qid=example.qid,
            depth=len(path_actions),
            frontier_entity_ids=(current_entity,),
            path_actions=path_actions,
            available_actions=(Action.stop(),) if len(path_actions) >= max_depth else action_set.actions,
        )

        if current_entity in gold:
            steps = path_steps + (TrajectoryStep(state, Action.stop().action_id),)
            action_metadata = "|".join(
                f"{action.source_id}::{action.relation_id}::{action.target_id}"
                for action in path_actions
            )
            results.append(
                Trajectory(
                    trajectory_id=f"{example.qid}::raw::{len(results)}",
                    qid=example.qid,
                    question=example.question,
                    steps=steps,
                    terminal_answer_ids=(current_entity,),
                    successful=True,
                    heuristic_score=_heuristic_score(example.question, path_actions),
                    # Grounded intermediate entities/endpoints are realizations
                    # of the same executable simple-chain query. Preserve the
                    # bound topic, ordered directed relations and distinct-node
                    # constraint in its canonical scoring representation.
                    canonical_unit=json.dumps({
                        "kind": "simple_relation_chain",
                        "topic": path_actions[0].source_id if path_actions else current_entity,
                        "relations": [action.relation_id for action in path_actions],
                        "distinct_vertices": True,
                    }, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
                    metadata=(
                        ("grounded_edges", action_metadata),
                        ("source_hop_diagnostic", str(example.source_hop)),
                    ),
                )
            )
            # A correct intermediate endpoint does not rule out longer executable
            # trajectories that reach another answer (Eq. 1).
            if len(results) >= max_trajectories:
                return
        if len(path_actions) >= max_depth:
            return

        remaining_after_action = max_depth - len(path_actions) - 1
        for action in action_set.actions:
            if action.kind == "stop":
                continue
            target_distance = distance_to_gold.get(action.target_id)
            if target_distance is None or target_distance > remaining_after_action:
                continue
            search(
                action.target_id,
                path_actions + (action,),
                path_steps + (TrajectoryStep(state, action.action_id),),
                visited | {action.target_id},
            )
            if len(results) >= max_trajectories or truncated:
                break

    for topic in example.topic_entity_ids:
        search(topic, (), (), frozenset({topic}))
        if len(results) >= max_trajectories or truncated:
            break

    return results, MiningAudit(
        qid=example.qid,
        expanded_states=expanded_states,
        full_edge_actions=full_edge_actions,
        retained_edge_actions=retained_edge_actions,
        successful_trajectories=len(results),
        truncated_by_state_budget=truncated,
    )
