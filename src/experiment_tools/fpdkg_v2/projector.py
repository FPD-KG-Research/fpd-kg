from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from collections.abc import Iterable
from typing import Any

from .schema import Trajectory


@dataclass(frozen=True, slots=True)
class StateProjection:
    state_id: str
    state_mass: float
    action_posterior: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "state_mass": self.state_mass,
            "action_posterior": self.action_posterior,
        }


@dataclass(frozen=True, slots=True)
class QuestionProjection:
    qid: str
    states: tuple[StateProjection, ...]
    candidate_posterior: dict[str, float]
    candidate_pool_mass: float
    projected_candidate_posterior: dict[str, float]
    frontier_retained_mass: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "states": [state.to_dict() for state in self.states],
            "frontier_retained_mass": self.frontier_retained_mass,
            "candidate_posterior": self.candidate_posterior,
            "candidate_pool_mass": self.candidate_pool_mass,
            "projected_candidate_posterior": self.projected_candidate_posterior,
        }


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    questions: dict[str, QuestionProjection]

    def to_dict(self) -> dict[str, Any]:
        return {qid: projection.to_dict() for qid, projection in self.questions.items()}


def project_trajectory_posteriors(
    trajectories: list[Trajectory],
    trajectory_posteriors: dict[str, dict[str, float]],
    gold_answers_by_qid: dict[str, set[str]],
    candidate_pool_by_qid: dict[str, set[str]] | None = None,
    *,
    deployment_actions_by_qid: dict[str, dict[str, Iterable[str]]] | None = None,
    decision_mapping_by_qid: dict[str, dict[tuple[str, str], tuple[str, str] | None]] | None = None,
    terminal_attributions_by_qid: dict[str, dict[str, dict[str, float]]] | None = None,
) -> ProjectionResult:
    """Project Eqs. 3/5 without using gold to construct candidate attribution.

    By default a trajectory's states are already deployment-visible and its
    terminal outputs are entity candidates. Other adapters must pass independent
    deployment supports and explicit decision/terminal mappings. Missing entries
    in an explicit mapping are unmappable, not permission to add support.
    Gold is used solely to validate the upstream answer-reaching label.
    """
    if decision_mapping_by_qid is not None and deployment_actions_by_qid is None:
        raise ValueError("An explicit decision mapping requires deployment action supports")
    by_qid: dict[str, list[Trajectory]] = defaultdict(list)
    for trajectory in trajectories:
        if trajectory.successful:
            by_qid[trajectory.qid].append(trajectory)
    if set(trajectory_posteriors) - set(by_qid):
        raise ValueError("Posterior contains questions absent from successful trajectories")

    output: dict[str, QuestionProjection] = {}
    for qid, all_rows in sorted(by_qid.items()):
        posterior = trajectory_posteriors.get(qid)
        # Eq. 2: no validated scoring unit means no teacher-derived targets.
        if not posterior:
            continue
        if len({row.trajectory_id for row in all_rows}) != len(all_rows):
            raise ValueError(f"Duplicate trajectory identifiers for {qid}")
        if set(posterior) - {row.trajectory_id for row in all_rows}:
            raise ValueError(f"Trajectory/posterior support mismatch for {qid}")
        if any(not math.isfinite(p) or p < 0 for p in posterior.values()):
            raise ValueError(f"Posterior probabilities must be finite and nonnegative for {qid}")
        if abs(sum(posterior.values()) - 1.0) > 1e-9:
            raise ValueError(f"Trajectory posterior must sum to one for {qid}")
        rows = [row for row in all_rows if row.trajectory_id in posterior]
        joint_mass: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        action_support: dict[str, tuple[str, ...]] = {}
        if deployment_actions_by_qid is not None:
            action_support = {
                state_id: tuple(sorted(set(actions)))
                for state_id, actions in deployment_actions_by_qid.get(qid, {}).items()
            }
        candidate_mass: dict[str, float] = defaultdict(float)
        gold_answers = gold_answers_by_qid.get(qid, set())

        for trajectory in rows:
            probability = float(posterior[trajectory.trajectory_id])
            if not set(trajectory.terminal_answer_ids) & gold_answers:
                raise ValueError(
                    f"Successful trajectory {trajectory.trajectory_id} has no gold-supported terminal answer"
                )
            step_weight = 1.0 / len(trajectory.steps)
            for step in trajectory.steps:
                pair = (step.state.state_id, step.selected_action_id)
                if decision_mapping_by_qid is not None:
                    pair = decision_mapping_by_qid.get(qid, {}).get(pair)
                if pair is None:
                    continue
                state_id, action_id = pair
                if deployment_actions_by_qid is None:
                    support = tuple(sorted(step.state.available_action_ids))
                    previous = action_support.setdefault(state_id, support)
                    if previous != support:
                        raise ValueError(f"Inconsistent deployment action support: {state_id}")
                if state_id not in action_support or action_id not in action_support[state_id]:
                    continue
                joint_mass[state_id][action_id] += probability * step_weight

            if terminal_attributions_by_qid is None:
                outputs = sorted(set(trajectory.terminal_answer_ids))
                attribution = {answer: 1.0 / len(outputs) for answer in outputs}
            else:
                attribution = terminal_attributions_by_qid.get(qid, {}).get(trajectory.trajectory_id, {})
            if any(not math.isfinite(value) or value < 0 for value in attribution.values()):
                raise ValueError("Terminal attribution must be finite and nonnegative")
            if sum(attribution.values()) > 1.0 + 1e-9:
                raise ValueError("Terminal attribution exceeds unit mass")
            for candidate_id, fraction in attribution.items():
                candidate_mass[candidate_id] += probability * fraction

        retained_mass = sum(sum(mass.values()) for mass in joint_mass.values())
        if retained_mass > 1.0 + 1e-9:
            raise AssertionError(f"Frontier retained mass exceeds one for {qid}")
        states: list[StateProjection] = []
        for state_id in sorted(joint_mass):
            raw_state_mass = sum(joint_mass[state_id].values())
            if raw_state_mass <= 0:
                continue
            states.append(StateProjection(
                state_id=state_id,
                state_mass=raw_state_mass / retained_mass,
                action_posterior={
                    action_id: joint_mass[state_id].get(action_id, 0.0) / raw_state_mass
                    for action_id in action_support[state_id]
                },
            ))
        pool = (
            set(candidate_mass) if candidate_pool_by_qid is None
            else candidate_pool_by_qid.get(qid, set())
        )
        pool_mass = sum(value for candidate, value in candidate_mass.items() if candidate in pool)
        if pool_mass < -1e-12 or pool_mass > 1.0 + 1e-9:
            raise AssertionError(f"Candidate pool mass out of range for {qid}: {pool_mass}")
        projected = (
            {candidate: candidate_mass.get(candidate, 0.0) / pool_mass for candidate in sorted(pool)}
            if pool_mass > 0 else {}
        )
        output[qid] = QuestionProjection(
            qid=qid,
            states=tuple(states),
            candidate_posterior=dict(sorted(candidate_mass.items())),
            candidate_pool_mass=pool_mass,
            projected_candidate_posterior=projected,
            frontier_retained_mass=retained_mass,
        )
    return ProjectionResult(questions=output)
