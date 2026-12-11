from __future__ import annotations

from dataclasses import dataclass

from .metaqa_backend import MetaQABoundedActionGenerator, MetaQAExample
from .schema import Action, VisibleState


@dataclass(frozen=True, slots=True)
class CandidateEvidence:
    candidate_id: str
    path_actions: tuple[Action, ...]
    path_entity_ids: tuple[str, ...]
    generator_score: float

    @property
    def evidence_text(self) -> str:
        if not self.path_actions:
            return f"candidate: {self.candidate_id}"
        pieces = [self.path_entity_ids[0]]
        for action in self.path_actions:
            pieces.extend((action.relation_id, action.target_id))
        return f"candidate: {self.candidate_id}; path: {' -> '.join(pieces)}"


@dataclass(frozen=True, slots=True)
class CandidatePoolAudit:
    qid: str
    expanded_paths: int
    full_edge_actions: int
    retained_edge_actions: int
    candidate_count_before_cap: int
    candidate_count: int
    retained_candidates_by_depth: tuple[tuple[int, int], ...]
    truncated_by_beam: bool


@dataclass(frozen=True, slots=True)
class _BeamPath:
    current_entity_id: str
    path_actions: tuple[Action, ...]
    path_entity_ids: tuple[str, ...]
    score: float


def build_candidate_pool(
    example: MetaQAExample,
    generator: MetaQABoundedActionGenerator,
    *,
    max_depth: int,
    beam_width: int,
    candidate_budget: int,
    deployment_actions_by_state: dict[str, set[str]] | None = None,
) -> tuple[list[CandidateEvidence], CandidatePoolAudit]:
    """Gold-independent fixed adapter, shared by training and inference.

    The frontier head is an auxiliary objective for this adapter. A candidate is
    an entity reached by a retained beam path, including STOP at a topic entity.
    Every expanded state, including depth-limit STOP states, is recorded for
    projecting offline decisions; mining cannot enlarge this support.
    """
    if max_depth <= 0 or beam_width <= 0 or candidate_budget <= 0:
        raise ValueError("Candidate generation limits must be positive")
    beam = [_BeamPath(topic, (), (topic,), 0.0)
            for topic in sorted(set(example.topic_entity_ids))][:beam_width]
    best_by_candidate: dict[str, CandidateEvidence] = {}
    expanded_paths = full_edge_actions = retained_edge_actions = 0
    truncated_by_beam = len(set(example.topic_entity_ids)) > beam_width
    for depth in range(max_depth + 1):
        children: list[_BeamPath] = []
        for path in beam:
            action_set = generator.generate(
                question=example.question,
                frontier_entity_ids=(path.current_entity_id,),
                visited_entity_ids=set(path.path_entity_ids),
            )
            actions = (Action.stop(),) if depth == max_depth else action_set.actions
            state = VisibleState(
                qid=example.qid, depth=depth,
                frontier_entity_ids=(path.current_entity_id,),
                path_actions=path.path_actions, available_actions=actions,
            )
            if deployment_actions_by_state is not None:
                deployment_actions_by_state[state.state_id] = set(state.available_action_ids)
            expanded_paths += 1
            if depth < max_depth:
                full_edge_actions += action_set.full_edge_count
                retained_edge_actions += action_set.retained_edge_count
            evidence = CandidateEvidence(
                path.current_entity_id, path.path_actions, path.path_entity_ids, path.score
            )
            previous = best_by_candidate.get(evidence.candidate_id)
            def preference(row: CandidateEvidence):
                return (len(row.path_actions), -row.generator_score,
                        tuple(action.action_id for action in row.path_actions))
            if previous is None or preference(evidence) < preference(previous):
                best_by_candidate[evidence.candidate_id] = evidence
            for action in actions:
                if action.kind == "stop":
                    continue
                relation_score, target_score, _ = generator.deployment_score(example.question, action)
                children.append(_BeamPath(
                    action.target_id, path.path_actions + (action,),
                    path.path_entity_ids + (action.target_id,),
                    path.score + relation_score + target_score,
                ))
        children.sort(key=lambda row: (-row.score,
                      tuple(action.action_id for action in row.path_actions), row.current_entity_id))
        truncated_by_beam |= len(children) > beam_width
        beam = children[:beam_width]
        if not beam:
            break
    candidates = sorted(best_by_candidate.values(), key=lambda row: (
        -row.generator_score, len(row.path_actions), row.candidate_id))
    before_cap = len(candidates)
    candidates = candidates[:candidate_budget]
    return candidates, CandidatePoolAudit(
        qid=example.qid, expanded_paths=expanded_paths,
        full_edge_actions=full_edge_actions, retained_edge_actions=retained_edge_actions,
        candidate_count_before_cap=before_cap, candidate_count=len(candidates),
        retained_candidates_by_depth=tuple(
            (depth, sum(len(row.path_actions) == depth for row in candidates))
            for depth in range(max_depth + 1)),
        truncated_by_beam=truncated_by_beam,
    )
