from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal


STOP_ACTION_ID = "__STOP__"


def stable_json_hash(payload: Any) -> str:
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Action:
    kind: Literal["edge", "stop"]
    source_id: str = ""
    relation_id: str = ""
    target_id: str = ""

    def __post_init__(self) -> None:
        if self.kind == "stop":
            if self.source_id or self.relation_id or self.target_id:
                raise ValueError("STOP must not carry an edge payload")
            return
        if self.kind != "edge":
            raise ValueError(f"Unsupported action kind: {self.kind}")
        if not self.source_id or not self.relation_id or not self.target_id:
            raise ValueError("Edge actions require source, relation, and target identifiers")

    @classmethod
    def stop(cls) -> "Action":
        return cls(kind="stop")

    @classmethod
    def edge(cls, source_id: str, relation_id: str, target_id: str) -> "Action":
        return cls(kind="edge", source_id=source_id, relation_id=relation_id, target_id=target_id)

    @property
    def action_id(self) -> str:
        if self.kind == "stop":
            return STOP_ACTION_ID
        return "edge::" + stable_json_hash(
            [self.source_id, self.relation_id, self.target_id]
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "source_id": self.source_id,
            "relation_id": self.relation_id,
            "target_id": self.target_id,
            "action_id": self.action_id,
        }


@dataclass(frozen=True, slots=True)
class VisibleState:
    qid: str
    depth: int
    frontier_entity_ids: tuple[str, ...]
    path_actions: tuple[Action, ...]
    available_actions: tuple[Action, ...]
    feature_payload: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.qid:
            raise ValueError("Visible states require a qid")
        if self.depth < 0:
            raise ValueError("State depth must be non-negative")
        if any(action.kind != "edge" for action in self.path_actions):
            raise ValueError("Visible path histories may contain only edge actions")
        if len(set(self.available_action_ids)) != len(self.available_action_ids):
            raise ValueError("Available actions must be unique")
        if STOP_ACTION_ID not in self.available_action_ids:
            raise ValueError("Every deployment action set must contain STOP")

    @property
    def path_action_ids(self) -> tuple[str, ...]:
        return tuple(action.action_id for action in self.path_actions)

    @property
    def available_action_ids(self) -> tuple[str, ...]:
        return tuple(action.action_id for action in self.available_actions)

    @property
    def visible_signature(self) -> str:
        return stable_json_hash(
            {
                "depth": self.depth,
                "frontier_entity_ids": self.frontier_entity_ids,
                "path_actions": [action.to_dict() for action in self.path_actions],
                "available_actions": [action.to_dict() for action in self.available_actions],
                "feature_payload": self.feature_payload,
            }
        )

    @property
    def state_id(self) -> str:
        return f"{self.qid}::{self.visible_signature}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "depth": self.depth,
            "frontier_entity_ids": list(self.frontier_entity_ids),
            "path_actions": [action.to_dict() for action in self.path_actions],
            "path_action_ids": list(self.path_action_ids),
            "available_actions": [action.to_dict() for action in self.available_actions],
            "available_action_ids": list(self.available_action_ids),
            "feature_payload": dict(self.feature_payload),
            "visible_signature": self.visible_signature,
            "state_id": self.state_id,
        }


@dataclass(frozen=True, slots=True)
class TrajectoryStep:
    state: VisibleState
    selected_action_id: str

    def __post_init__(self) -> None:
        if self.selected_action_id not in self.state.available_action_ids:
            raise ValueError(
                f"Selected action {self.selected_action_id} is absent from state support"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.to_dict(),
            "selected_action_id": self.selected_action_id,
        }


@dataclass(frozen=True, slots=True)
class Trajectory:
    trajectory_id: str
    qid: str
    question: str
    steps: tuple[TrajectoryStep, ...]
    terminal_answer_ids: tuple[str, ...]
    successful: bool
    heuristic_score: float | None = None
    llm_score: float | None = None
    metadata: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    # Adapter-provided canonical *scoring* representation. It must preserve
    # direction, bindings, operator order, and constraint scope (paper Eq. 2).
    # None deliberately uses the conservative grounded-execution identity.
    canonical_unit: str | None = None

    def __post_init__(self) -> None:
        if not self.trajectory_id or not self.qid:
            raise ValueError("Trajectories require trajectory_id and qid")
        if not self.steps:
            raise ValueError("Trajectories must include at least the STOP decision")
        if any(step.state.qid != self.qid for step in self.steps):
            raise ValueError("Trajectory and state qids must match")
        if self.steps[-1].selected_action_id != STOP_ACTION_ID:
            raise ValueError("The final trajectory action must be STOP")
        if any(step.selected_action_id == STOP_ACTION_ID for step in self.steps[:-1]):
            raise ValueError("STOP may occur only at the end of a trajectory")
        if self.successful and not self.terminal_answer_ids:
            raise ValueError("Successful trajectories require terminal answers")
        for name, value in (("heuristic_score", self.heuristic_score), ("llm_score", self.llm_score)):
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.canonical_unit is not None and not self.canonical_unit:
            raise ValueError("An explicit canonical scoring unit must not be empty")

    @property
    def grounded_action_ids(self) -> tuple[str, ...]:
        return tuple(
            step.selected_action_id
            for step in self.steps
            if step.selected_action_id != STOP_ACTION_ID
        )

    @property
    def canonical_key(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return self.grounded_action_ids, tuple(sorted(set(self.terminal_answer_ids)))

    @property
    def canonical_id(self) -> str:
        return f"{self.qid}::traj::{stable_json_hash(self.canonical_key)}"

    @property
    def scoring_unit_id(self) -> str:
        if self.canonical_unit is not None:
            return self.canonical_unit
        # Full decision state also preserves adapter constraint/binding payload;
        # selected edge IDs alone are not proof of semantic equivalence.
        return f"{self.qid}::unit::{stable_json_hash(self.execution_key)}"

    @property
    def execution_key(self) -> tuple:
        """Exact adapter decisions plus denotation, separate from scoring units."""
        return (
            tuple((step.state.visible_signature, step.selected_action_id) for step in self.steps),
            tuple(sorted(set(self.terminal_answer_ids))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "canonical_id": self.canonical_id,
            "canonical_unit": self.canonical_unit,
            "scoring_unit_id": self.scoring_unit_id,
            "qid": self.qid,
            "question": self.question,
            "steps": [step.to_dict() for step in self.steps],
            "terminal_answer_ids": list(self.terminal_answer_ids),
            "successful": self.successful,
            "heuristic_score": self.heuristic_score,
            "llm_score": self.llm_score,
            "metadata": dict(self.metadata),
        }
